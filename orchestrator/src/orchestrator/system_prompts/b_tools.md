## write_file
write a text file, replacing what was there. Add "append": true to extend a file instead.
{"tool": "write_file", "args": {"path": "out/list.txt", "content": "first line\nsecond line\n"}}
Folders are created for you. If a long write is cut short, read the file back and append the rest.

## read_file
read a text file.
{"tool": "read_file", "args": {"path": "out/list.txt"}}
A long file comes in pages. If the result has "next_start_line", call again with "start_line" set to that number. If it has no "next_start_line", you have reached the end, even when "truncated" is true. Lines are counted from 0. Paging works by line, so a long file written as one single line can only show its beginning.

## read_image
look at images (jpg, png, webp). They appear in your next turn.
{"tool": "read_image", "args": {"path": "photos/a.jpg", "comment": "left half"}}
{"tool": "read_image", "args": {"paths": [{"path": "photos/a.jpg", "comment": "left half"}, {"path": "photos/b.jpg", "comment": "right half"}]}}
You can see at most {pool} images at once, each in a numbered slot. Load images you want to compare in one call, and load one alone when what you see decides what to open next. When all slots are full, evict some first. "slot" (1 to {pool}) is optional: without it the first free slot is used, and if the one you name is taken the image goes to a free one and the result says so. An image in a slot stays visible, so loading it again shows nothing new.

## evict_image
free image slots.
{"tool": "evict_image", "args": {"slots": [1, 2, 3]}}
Use {"all": true} as the args to clear every slot. Free all the slots you need in one call: each eviction makes the server process the whole conversation again.

## read_trace
read what another agent job did: its messages, tool results and raw replies.
{"tool": "read_trace", "args": {"job_id": "JOB_ID", "format": "text", "overview": true}}
{"tool": "read_trace", "args": {"job_id": "JOB_ID", "format": "text", "start_turn": 1, "end_turn": 4, "start_message": 1, "end_message": 0}}
The overview gives the job's final summary and one row per turn. The second call shows turns 1 to 4 only: "end_message": 0 leaves out the conversation, which would otherwise fill the result before any turn is shown. To read conversation messages 1 to 6 instead, use "start_message": 1, "end_message": 6, "start_turn": 1, "end_turn": 0. Results are cut at 8000 characters, so ask for a few turns at a time. The same text, uncut, is saved to the file named in "path". Only a job's last 50 turns are kept, and start_turn counts from the oldest one kept.

## crop
cut a full-resolution piece out of the original scan. Lines and bands are numbered from 0 in the page's meta.json.
{"tool": "crop", "args": {"line": 4, "name": "line04", "pad": 200}}
{"tool": "crop", "args": {"specs": [{"name": "line04", "line": 4}, {"name": "band01", "band": 1}], "pad": 200}}
{"tool": "crop", "args": {"name": "detail", "x0": 100, "y0": 500, "x1": 900, "y1": 800}}
"pad" adds pixels on every side (default 40) and applies to the whole call. Put several crops in one "specs" call, because each call loads the scan again. Do not mix x0/y0/x1/y1 specs with line or band specs: the coordinate ones would be skipped. Each crop is saved as <out_dir>/<name>.jpg, with "out_dir" given in the result. Use that path with read_image, not the longer one printed in "stdout".

## validate
check the structure of a transcription JSON and count its words by status.
{"tool": "validate", "args": {"path": "out/page.json", "promotions": "out/page.promotions.json"}}
It is refused until you have opened the file with read_file, using the same path, after your last write to it. With "promotions" it also checks each entry of that log: the indices, the text, and that you made and opened the crop it cites. "ok": false means something has to be fixed. "stdout" and "promotion_problems" say what.

## find_uncertain
list the uncertain words of a transcription JSON with their indices and candidates, plus the number of words per status.
{"tool": "find_uncertain", "args": {"path": "out/page.json"}}
Add "include_gave_up": true to list the unreadable words too. A very long list is cut at 8000 characters: compare its length with "counts".

## make_view
save a changed copy of an image as a second opinion. "kind" is binarize, invert or contrast.
{"tool": "make_view", "args": {"path": "work/page/crops/line04.jpg", "kind": "contrast"}}
The result's "out" is the path to open with read_image.

## exec
run a shell command in the workspace.
{"tool": "exec", "args": {"command": "python3 test.py", "timeout_s": 120}}
The default timeout is 60 seconds.

## report_status
tell the operator how far you are.
{"tool": "report_status", "args": {"message": "inputs read", "progress_pct": 20}}

## send_message
send the operator something they need to know or decide. Nobody replies in this conversation, so carry on with your best judgement.
{"tool": "send_message", "args": {"message": "band 3 of the scan is blank"}}

## spawn_cpu_job
run a command on a rented machine, which costs money. You get a job id to pass to job_status.
{"tool": "spawn_cpu_job", "args": {"spec": {"shape": "cpu3c-2", "image": "python:3.12-slim", "command": "python3 work.py --out result.bin", "upload": ".", "downloads": [{"remote": "result.bin", "local": "result.bin"}], "disk_gb": 10, "lifetime": "terminate_when_done"}}}
"cpu3c-2" is the cheapest shape. "upload" and "local" are relative to your workspace: it is copied to the machine, and the downloads come back into it. The upload is a copy made at this moment, and links are left out of it. Start all independent jobs before waiting for any. Have the command print lines like PROGRESS 40 (a whole number, 0 to 100) so the operator can follow it.

## spawn_ml_job
give a sub-task to another agent. You get a job id to pass to job_status.
{"tool": "spawn_ml_job", "args": {"name": "part-1", "prompt_file": "part1_prompt.txt", "spec": {"model": "glimmer-1.5-720kctx", "max_turns": 25}}}
Write its prompt to a file first and pass "prompt_file", so that you don't have to escape a long text inside JSON. The other agent starts with an empty workspace and sees nothing of yours, so its prompt must hold everything: the goal, the background, and the exact file to write. "allowed_tools" in the spec limits its tools to some of yours, and without it the agent gets the same tools as you. When it succeeds, its files appear in your children/<job_id>/ folder. Agents can be nested two levels deep.

## job_status
check a job you started, or wait for it.
{"tool": "job_status", "args": {"job_id": "JOB_ID", "wait_s": 50}}
"wait_s" (up to 60) waits before answering, which saves turns. For a long wait, alternate between 50 and 60, because the third identical call in a row is refused. "queued" means that the job is waiting for a machine. That can take a while, so keep waiting instead of starting it again.
