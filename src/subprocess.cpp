#include "azgo/subprocess.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char** environ;

namespace azgo {

namespace {

constexpr double kKillGraceSeconds = 5.0;
constexpr int kPollMillis = 50;

// The process groups of the children being waited for, for the signal
// handlers: a fixed table of atomics, which a handler may read.
constexpr int kMaxChildren = 256;
std::atomic<pid_t> gChildren[kMaxChildren];

int registerChild(pid_t pid) {
    for (int i = 0; i < kMaxChildren; ++i) {
        pid_t empty = 0;
        if (gChildren[i].compare_exchange_strong(empty, pid)) return i;
    }
    return -1;   // full: the child is still waited for, just not forwarded to
}

void unregisterChild(int slot) {
    if (slot >= 0) gChildren[slot] = 0;
}

extern "C" void forwardAndDie(int sig) {
    for (int i = 0; i < kMaxChildren; ++i) {
        const pid_t pid = gChildren[i].load();
        if (pid > 0) kill(-pid, SIGTERM);
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

// Owns the spawn attributes and file actions, so every path frees them.
struct SpawnSetup {
    posix_spawnattr_t attr;
    posix_spawn_file_actions_t actions;
    int initialized = 0;
    SpawnSetup() {
        if (posix_spawnattr_init(&attr) == 0) ++initialized;
        if (posix_spawn_file_actions_init(&actions) == 0) ++initialized;
    }
    ~SpawnSetup() {
        if (initialized == 2) {
            posix_spawn_file_actions_destroy(&actions);
            posix_spawnattr_destroy(&attr);
        }
    }
};

} // namespace

ProcessResult runProcess(const std::vector<std::string>& argv, const std::string& logPath,
                         double timeoutSeconds, const std::string& stdinPath) {
    ProcessOptions options;
    options.log = logPath;
    options.timeout = timeoutSeconds;
    options.stdinPath = stdinPath;
    return runProcess(argv, options);
}

ProcessResult runProcess(const std::vector<std::string>& argv, const ProcessOptions& options) {
    if (argv.empty()) throw std::invalid_argument("runProcess: no program");
    ProcessResult result;
    SpawnSetup s;
    if (s.initialized != 2) {
        result.error = "posix_spawn setup failed";
        return result;
    }
    // A clean signal mask and default dispositions, in a new process group.
    sigset_t none, all;
    sigemptyset(&none);
    sigfillset(&all);
    short flags = POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETPGROUP;
#ifdef __APPLE__
    // Only the descriptors the file actions below set up reach the child;
    // nothing else of ours does (no other child's held stdin, above all).
    // glibc gets the same from a file action below; on other systems the
    // coordinator's own files would have to be close-on-exec.
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    int pipeFds[2] = {-1, -1};
    if (options.holdStdin) {
#ifdef __linux__
        const int made = pipe2(pipeFds, O_CLOEXEC);   // atomically close-on-exec
#else
        // POSIX_SPAWN_CLOEXEC_DEFAULT keeps it from other children meanwhile.
        const int made = pipe(pipeFds);
#endif
        if (made != 0) {
            result.error = std::string("pipe: ") + std::strerror(errno);
            return result;
        }
        fcntl(pipeFds[0], F_SETFD, FD_CLOEXEC);
        fcntl(pipeFds[1], F_SETFD, FD_CLOEXEC);
    }
    auto closePipe = [&](int which) {
        if (pipeFds[which] >= 0) close(pipeFds[which]);
        pipeFds[which] = -1;
    };
    const std::string in = options.stdinPath.empty() ? "/dev/null" : options.stdinPath;
    const std::string out = options.log.empty() ? "/dev/null" : options.log;
    int rc = posix_spawnattr_setsigmask(&s.attr, &none);
    if (rc == 0) rc = posix_spawnattr_setsigdefault(&s.attr, &all);
    if (rc == 0) rc = posix_spawnattr_setpgroup(&s.attr, 0);
    if (rc == 0) rc = posix_spawnattr_setflags(&s.attr, flags);
    posix_spawn_file_actions_t* actions = &s.actions;
    if (rc == 0)
        rc = options.holdStdin ? posix_spawn_file_actions_adddup2(actions, pipeFds[0], 0)
                               : posix_spawn_file_actions_addopen(actions, 0, in.c_str(), O_RDONLY, 0);
    if (rc == 0)
        rc = posix_spawn_file_actions_addopen(actions, 1, out.c_str(),
                                              O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (rc == 0) rc = posix_spawn_file_actions_adddup2(&s.actions, 1, 2);
#if !defined(__APPLE__) && AZGO_SPAWN_CLOSES_INHERITED_FDS
    // What POSIX_SPAWN_CLOEXEC_DEFAULT does on macOS: every descriptor
    // above stderr is closed in the child, so files this process opened
    // without close-on-exec (fopen, std::ofstream) stay here.
    if (rc == 0) rc = posix_spawn_file_actions_addclosefrom_np(&s.actions, 3);
#endif
    if (rc != 0) {
        closePipe(0);
        closePipe(1);
        result.error = std::string("posix_spawn setup: ") + std::strerror(rc);
        return result;
    }
    std::vector<char*> args;
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);

    pid_t pid = 0;
    rc = posix_spawnp(&pid, args[0], &s.actions, &s.attr, args.data(), environ);
    closePipe(0);   // the child has its copy; ours would hide the end of file
    if (rc != 0) {
        closePipe(1);
        result.error = "cannot run " + argv[0] + ": " + std::strerror(rc);
        return result;
    }
    const int slot = registerChild(pid);

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
    bool termSent = false, killSent = false;
    double termAt = 0;
    int pollMillis = 1;
    for (;;) {
        // Has it ended? Without reaping it yet, so its process group still
        // names it and cannot be reused before the group is finished below.
        siginfo_t info;
        std::memset(&info, 0, sizeof info);
        const int w = waitid(P_PID, static_cast<id_t>(pid), &info, WEXITED | WNOHANG | WNOWAIT);
        if (w == 0 && info.si_pid == pid) break;
        if (w < 0 && errno != EINTR) {
            result.error = std::string("waitid: ") + std::strerror(errno);
            break;
        }
        const double t = elapsed();
        const bool cancelled = options.cancel && options.cancel->load();
        if (!termSent && ((options.timeout > 0 && t >= options.timeout) || cancelled)) {
            kill(-pid, SIGTERM);   // the whole group: ssh, or a shell, and what it started
            termSent = true;
            termAt = t;
            if (cancelled) result.cancelled = true;
            else result.timedOut = true;
        } else if (termSent && !killSent && t >= termAt + kKillGraceSeconds) {
            kill(-pid, SIGKILL);
            killSent = true;
        }
        // Short processes are reaped at once; long ones are polled every 50 ms.
        std::this_thread::sleep_for(std::chrono::milliseconds(pollMillis));
        pollMillis = std::min(kPollMillis, pollMillis * 2);
    }
    // What is left of a group that was told to stop (a grandchild that
    // ignored SIGTERM) goes before the leader is reaped.
    if (termSent) kill(-pid, SIGKILL);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    unregisterChild(slot);
    closePipe(1);   // only now may a held child see the end of its stdin
    if (WIFEXITED(status) && !termSent) result.exitCode = WEXITSTATUS(status);
    if (WIFSIGNALED(status)) result.signal = WTERMSIG(status);
    return result;
}

// ---- ChildProcess ----------------------------------------------------------------

namespace {
double monotonicSeconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

ChildProcess::ChildProcess(const std::vector<std::string>& argv, const std::string& log) {
    if (argv.empty()) throw std::invalid_argument("ChildProcess: no program");
    SpawnSetup s;
    if (s.initialized != 2) {
        result_.error = "posix_spawn setup failed";
        return;
    }
    sigset_t none, all;
    sigemptyset(&none);
    sigfillset(&all);
    short flags = POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETPGROUP;
#ifdef __APPLE__
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;   // only the descriptors set up below reach the child
#endif
    int toChild[2] = {-1, -1}, fromChild[2] = {-1, -1};
#ifdef __linux__
    const bool piped = pipe2(toChild, O_CLOEXEC) == 0 && pipe2(fromChild, O_CLOEXEC) == 0;
#else
    const bool piped = pipe(toChild) == 0 && pipe(fromChild) == 0;
#endif
    auto closeAll = [&] {
        for (int* fd : {&toChild[0], &toChild[1], &fromChild[0], &fromChild[1]})
            if (*fd >= 0) {
                close(*fd);
                *fd = -1;
            }
    };
    if (!piped) {
        result_.error = std::string("pipe: ") + std::strerror(errno);
        closeAll();
        return;
    }
    for (int fd : {toChild[0], toChild[1], fromChild[0], fromChild[1]}) fcntl(fd, F_SETFD, FD_CLOEXEC);
#ifdef __APPLE__
    // Our end of its stdin: a write after the child is gone fails with
    // EPIPE instead of raising SIGPIPE (writeAll handles it elsewhere too).
    fcntl(toChild[1], F_SETNOSIGPIPE, 1);
#endif
    const std::string err = log.empty() ? "/dev/null" : log;
    int rc = posix_spawnattr_setsigmask(&s.attr, &none);
    if (rc == 0) rc = posix_spawnattr_setsigdefault(&s.attr, &all);
    if (rc == 0) rc = posix_spawnattr_setpgroup(&s.attr, 0);
    if (rc == 0) rc = posix_spawnattr_setflags(&s.attr, flags);
    if (rc == 0) rc = posix_spawn_file_actions_adddup2(&s.actions, toChild[0], 0);
    if (rc == 0) rc = posix_spawn_file_actions_adddup2(&s.actions, fromChild[1], 1);
    if (rc == 0)
        rc = posix_spawn_file_actions_addopen(&s.actions, 2, err.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
#if !defined(__APPLE__) && AZGO_SPAWN_CLOSES_INHERITED_FDS
    if (rc == 0) rc = posix_spawn_file_actions_addclosefrom_np(&s.actions, 3);
#endif
    if (rc != 0) {
        closeAll();
        result_.error = std::string("posix_spawn setup: ") + std::strerror(rc);
        return;
    }
    std::vector<char*> args;
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    pid_t pid = 0;
    rc = posix_spawnp(&pid, args[0], &s.actions, &s.attr, args.data(), environ);
    // The child has its copies; ours would hide its end of file and ours.
    close(toChild[0]);
    close(fromChild[1]);
    if (rc != 0) {
        close(toChild[1]);
        close(fromChild[0]);
        result_.error = "cannot run " + argv[0] + ": " + std::strerror(rc);
        return;
    }
    pid_ = pid;
    in_ = toChild[1];
    out_ = fromChild[0];
    slot_ = registerChild(pid);
}

ChildProcess::~ChildProcess() {
    if (pid_ > 0 && !waited_) {
        stop();
        wait();
    }
    std::lock_guard<std::mutex> lock(inMutex_);
    if (in_ >= 0) close(in_);
    if (out_ >= 0) close(out_);
}

bool ChildProcess::send(const std::string& text) {
    std::lock_guard<std::mutex> lock(inMutex_);
    return in_ >= 0 && writeAll(in_, text);
}

long ChildProcess::receive(char* buf, size_t size, double timeoutSeconds) {
    if (out_ < 0) return 0;
    pollfd p{out_, POLLIN, 0};
    const int ms = timeoutSeconds <= 0 ? 0 : static_cast<int>(std::min(timeoutSeconds * 1000.0, 2.0e9));
    const int ready = poll(&p, 1, ms);
    if (ready <= 0) return -1;   // nothing in time (or interrupted: the caller asks again)
    for (;;) {
        const ssize_t got = read(out_, buf, size);
        if (got < 0 && errno == EINTR) continue;
        return got < 0 ? 0 : static_cast<long>(got);   // an error reads as end of file
    }
}

void ChildProcess::stop() {
    std::lock_guard<std::mutex> lock(inMutex_);
    if (in_ >= 0) {
        close(in_);   // its stdin ends: a stream stops at once
        in_ = -1;
    }
    if (pid_ > 0 && !waited_ && !termSent_) {
        kill(-pid_, SIGTERM);   // the whole group: ssh, and what it started
        termSent_ = true;
        termAt_ = monotonicSeconds();
    }
}

ProcessResult ChildProcess::wait() {
    if (waited_ || pid_ <= 0) {
        waited_ = true;
        return result_;
    }
    bool killSent = false;
    for (;;) {
        siginfo_t info;
        std::memset(&info, 0, sizeof info);
        const int w = waitid(P_PID, static_cast<id_t>(pid_), &info, WEXITED | WNOHANG | WNOWAIT);
        if (w == 0 && info.si_pid == pid_) break;
        if (w < 0 && errno != EINTR) {
            result_.error = std::string("waitid: ") + std::strerror(errno);
            break;
        }
        if (termSent_ && !killSent && monotonicSeconds() >= termAt_ + kKillGraceSeconds) {
            kill(-pid_, SIGKILL);
            killSent = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kPollMillis));
    }
    if (termSent_) kill(-pid_, SIGKILL);   // what is left of a group told to stop
    int status = 0;
    while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {
    }
    unregisterChild(slot_);
    waited_ = true;
    if (WIFEXITED(status) && !termSent_) result_.exitCode = WEXITSTATUS(status);
    if (WIFSIGNALED(status)) result_.signal = WTERMSIG(status);
    result_.cancelled = termSent_;
    return result_;
}

bool ChildProcess::exited(double timeoutSeconds) {
    if (waited_ || pid_ <= 0) return true;
    const double deadline = monotonicSeconds() + std::max(0.0, timeoutSeconds);
    for (;;) {
        siginfo_t info;
        std::memset(&info, 0, sizeof info);
        const int w = waitid(P_PID, static_cast<id_t>(pid_), &info, WEXITED | WNOHANG | WNOWAIT);
        if (w == 0 && info.si_pid == pid_) return true;
        if (w < 0 && errno != EINTR) return true;   // wait() reports the error
        const double left = deadline - monotonicSeconds();
        if (left <= 0) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(
            std::min<long>(kPollMillis, static_cast<long>(left * 1000) + 1)));
    }
}

bool writeAll(int fd, const std::string& data) {
    sigset_t pipeOnly, old;
    sigemptyset(&pipeOnly);
    sigaddset(&pipeOnly, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &pipeOnly, &old);
    // Was a SIGPIPE pending already (not ours to take back)?
    sigset_t before;
    sigpending(&before);
    const bool pendingBefore = sigismember(&before, SIGPIPE) == 1;
    bool ok = true;
    size_t done = 0;
    int error = 0;
    while (done < data.size()) {
        const ssize_t n = write(fd, data.data() + done, data.size() - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            error = errno;
            ok = false;
            break;
        }
        done += static_cast<size_t>(n);
    }
    if (!ok && error == EPIPE && !pendingBefore) {
        // The SIGPIPE this write raised is pending on this thread: take it.
        sigset_t pending;
        sigpending(&pending);
        if (sigismember(&pending, SIGPIPE) == 1) {
            int sig = 0;
            sigwait(&pipeOnly, &sig);
        }
    }
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
    errno = error;
    return ok;
}

void forwardTerminationSignals() {
    struct sigaction sa;
    std::memset(&sa, 0, sizeof sa);
    sa.sa_handler = forwardAndDie;
    sigemptyset(&sa.sa_mask);
    for (int sig : {SIGINT, SIGTERM, SIGHUP}) {
        // A signal this process was started ignoring (nohup, a background
        // job's SIGINT) stays ignored: forwarding it would make it fatal.
        struct sigaction old;
        if (sigaction(sig, nullptr, &old) == 0 && old.sa_handler == SIG_IGN) continue;
        sigaction(sig, &sa, nullptr);
    }
}

} // namespace azgo
