#!/bin/sh
# Start the command of `podctl run`, once, however often this is sent.
# Arguments: the run's id and the working directory. The command is in the run's folder.
#
# Prints the id once the command is safely started. Then it stays, without any connection to
# ssh, waits for the command and writes its exit code to `rc`, in one step and last.
# Exits with 4 if the run's folder is gone, and 5 if the command can't be started.
dir=$HOME/.podctl/$1
[ -f "$dir/command" ] || exit 4

if ! mkdir "$dir/started"; then # an earlier attempt got here, but its answer was lost
  [ -d "$dir/started" ] || exit 5
  tries=0
  while [ ! -s "$dir/pid" ] && [ "$tries" -lt 10 ]; do
    tries=$((tries + 1))
    sleep 1
  done
  echo "$1"
  exit 0
fi

: >>"$dir/output" && echo "$$" >"$dir/pid.new" && mv "$dir/pid.new" "$dir/pid" || exit 5
exec 3>&1 </dev/null >>"$dir/output" 2>&1
(echo "$1" >&3) # in a subshell: if the connection is gone, only that one dies
exec 3>&-

# A session of its own, so that a job which kills its process group doesn't take us along.
detach=
if command -v setsid >/dev/null; then detach=setsid; fi
# SHLVL=0: bash then reads ~/.bashrc, as it does for a command that sshd starts.
# shellcheck disable=SC2086 # $detach may be empty
cd "$2" && SHLVL=0 $detach "${SHELL:-/bin/sh}" -c "$(cat "$dir/command")"
echo "$?" >"$dir/rc.new" && mv "$dir/rc.new" "$dir/rc"
