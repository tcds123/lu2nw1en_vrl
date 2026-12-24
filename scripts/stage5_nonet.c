/* Stage 5 seccomp no-network filter for evaluator children (LD_PRELOAD shim).
 * Denies socket/connect/socketpair/sendto/recvfrom/sendmsg/recvmsg/sendmmsg/recvmmsg
 * for all address families (AF_INET/AF_INET6/AF_UNIX/AF_NETLINK...), i.e. no outbound
 * network and no host service sockets. Constructed once; children inherit. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <stdlib.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stdarg.h>

#define DENY_SYSCALL(nr) \
  BPF_JUMP(BPF_JMP + BPF_JEQ + BPF_K, (nr), 0, 1), \
  BPF_STMT(BPF_RET + BPF_K, SECCOMP_RET_ERRNO | EPERM)

static int install(void) {
  struct sock_filter f[] = {
    BPF_STMT(BPF_LD + BPF_W + BPF_ABS, offsetof(struct seccomp_data, nr)),
    DENY_SYSCALL(__NR_socket),
    DENY_SYSCALL(__NR_connect),
    DENY_SYSCALL(__NR_socketpair),
    DENY_SYSCALL(__NR_sendto),
    DENY_SYSCALL(__NR_recvfrom),
    DENY_SYSCALL(__NR_sendmsg),
    DENY_SYSCALL(__NR_recvmsg),
    DENY_SYSCALL(__NR_sendmmsg),
    DENY_SYSCALL(__NR_recvmmsg),
    DENY_SYSCALL(__NR_accept),
    DENY_SYSCALL(__NR_accept4),
    DENY_SYSCALL(__NR_bind),
    DENY_SYSCALL(__NR_listen),
    BPF_STMT(BPF_RET + BPF_K, SECCOMP_RET_ALLOW),
  };
  struct sock_fprog p = { (unsigned short)(sizeof(f) / sizeof(f[0])), f };
  if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) return -1;
  return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &p);
}

__attribute__((constructor)) static void stage5_nonet_init(void) {
  const char *on = getenv("STAGE5_NONET");
  if (on && on[0] == '1') {
    if (install() != 0) {
      /* fail closed: without the filter the process must not run */
      _exit(99);
    }
    fprintf(stderr, "stage5_nonet: seccomp filter installed\n");
  }
}
