//go:build linux

package netguard

import (
	"fmt"
	"os/exec"
	"syscall"
)

const (
	prSetDumpable   = 4
	prSetNoNewPrivs = 38
)

// HardenProcessMemory disables core dumps (RLIMIT_CORE=0) and restricts default file creation mask (umask 0077).
// Call LockProcessDumpable() after spawning any CLONE_NEWUSER child processes, because PR_SET_DUMPABLE=0
// makes /proc/<pid>/uid_map root-owned and prevents unprivileged userns mapping.
func HardenProcessMemory() error {
	syscall.Umask(0o077)

	zeroCore := syscall.Rlimit{Cur: 0, Max: 0}
	if err := syscall.Setrlimit(syscall.RLIMIT_CORE, &zeroCore); err != nil {
		return fmt.Errorf("netguard: failed disabling core dumps (RLIMIT_CORE): %w", err)
	}
	return nil
}

// LockProcessDumpable blocks ptrace memory inspection (PR_SET_DUMPABLE=0) and privilege escalation
// (PR_SET_NO_NEW_PRIVS=1). Must be called before serving any prompts.
func LockProcessDumpable() error {
	if _, _, errno := syscall.RawSyscall(syscall.SYS_PRCTL, prSetDumpable, 0, 0); errno != 0 {
		return fmt.Errorf("netguard: failed setting PR_SET_DUMPABLE=0: %w", errno)
	}

	// Best-effort PR_SET_NO_NEW_PRIVS=1 (requires arg3..arg5 == 0) so child processes can never escalate privileges.
	_, _, _ = syscall.RawSyscall6(syscall.SYS_PRCTL, prSetNoNewPrivs, 1, 0, 0, 0, 0)
	return nil
}

// IsolationMode describes how the inference engine subprocess's network stack is isolated.
type IsolationMode string

const (
	IsolationNetNS      IsolationMode = "linux-netns-direct"   // CLONE_NEWNET (CAP_SYS_ADMIN / root)
	IsolationUserNetNS  IsolationMode = "linux-user-netns"     // CLONE_NEWUSER | CLONE_NEWNET (unprivileged)
	IsolationHostAirGap IsolationMode = "container-airgapped"  // Parent namespace itself is already air-gapped
	IsolationUnshared   IsolationMode = "none-explicit-optout" // Only when explicitly permitted for testing
)

// ProbeNetNSCapability tests whether the current Linux kernel and user privileges permit
// spawning a child process inside an empty network namespace (CLONE_NEWNET).
func ProbeNetNSCapability() (IsolationMode, *syscall.SysProcAttr, error) {
	trueBin, err := exec.LookPath("true")
	if err != nil {
		trueBin = "/bin/true"
	}

	// 1. Try direct CLONE_NEWNET (works when running as root or with CAP_SYS_ADMIN).
	directAttr := &syscall.SysProcAttr{
		Cloneflags: syscall.CLONE_NEWNET,
		Pdeathsig:  syscall.SIGKILL,
	}
	cmd := exec.Command(trueBin)
	cmd.SysProcAttr = directAttr
	if err := cmd.Run(); err == nil {
		return IsolationNetNS, directAttr, nil
	}

	// 2. Try unprivileged user + network namespace (CLONE_NEWUSER | CLONE_NEWNET).
	uid := syscall.Getuid()
	gid := syscall.Getgid()
	userNetAttr := &syscall.SysProcAttr{
		Cloneflags: syscall.CLONE_NEWUSER | syscall.CLONE_NEWNET,
		UidMappings: []syscall.SysProcIDMap{
			{ContainerID: uid, HostID: uid, Size: 1},
		},
		GidMappingsEnableSetgroups: false,
		GidMappings: []syscall.SysProcIDMap{
			{ContainerID: gid, HostID: gid, Size: 1},
		},
		Pdeathsig: syscall.SIGKILL,
	}
	cmd2 := exec.Command(trueBin)
	cmd2.SysProcAttr = userNetAttr
	if err := cmd2.Run(); err == nil {
		return IsolationUserNetNS, userNetAttr, nil
	} else {
		return "", nil, fmt.Errorf("netguard: kernel blocked CLONE_NEWNET (%w)", err)
	}
}
