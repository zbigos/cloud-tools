#!/bin/sh
# Send the output of a command that run-start.sh started, from a byte offset on, until it ends.
# Arguments: the run's id and the offset.
#
# stdout: the id on a line of its own, then the output. Whatever comes before the id was
# printed by a shell startup file. At the end, stderr gets "<id> exit <code>".
# Exits with 3 if the command is gone without an exit code, and 4 if the run's folder is gone.
dir=$HOME/.podctl/$1
[ -f "$dir/output" ] || exit 4
exec 3<"$dir/output"
echo "$$" >"$dir/follower" # a reader whose connection was lost sees this and leaves

alive() {
  read -r pid <"$dir/pid" || return 1
  # After a restart the number can belong to another process, so look at its arguments too.
  case $(tr '\0' ' ' 2>/dev/null <"/proc/$pid/cmdline") in
    *"$1"*) return 0 ;;
    *) return 1 ;;
  esac
}

# Go to the offset by reading. Not with `tail -c +N <&3`: where the file position is after that
# depends on whose tail it is. dd reads no more than it was told to, and we check that.
dd bs=65536 count="$(($2 / 65536))" <&3 >/dev/null 2>&1
dd bs=1 count="$(($2 % 65536))" <&3 >/dev/null 2>&1
position=$(sed -n 's/^pos:[[:space:]]*//p' "/proc/$$/fdinfo/3")
if [ "$position" != "$2" ]; then
  echo "can't skip to byte $2 of the output, got to '$position'" >&2
  exit 1
fi

echo "$1"
while :; do
  over=
  # The order matters: a command that ends between the two checks has written its code.
  if ! alive "$1" 2>/dev/null; then over=yes; fi
  if [ -f "$dir/rc" ]; then over=yes; fi
  cat <&3 || exit 1 # goes on where the last read stopped
  if [ -n "$over" ]; then break; fi
  read -r newest <"$dir/follower"
  [ "$newest" = "$$" ] || exit 1
  sleep 0.5 2>/dev/null || sleep 1
done
[ -f "$dir/rc" ] || exit 3
echo "$1 exit $(cat "$dir/rc")" >&2
