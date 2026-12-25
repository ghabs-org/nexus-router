# Separate Orca server for the Ghabs pilot

**Nobody has run this guide.** Its options were checked against the installed help
and code of Orca 1.4.319, Codex 0.180.0, Claude Code 2.1.358, Antigravity 1.6.4 and
systemd on 2026-12-25. The owner runs every step by hand, only for the test. Stop
at the first unexpected result.

**Do not use the plain `orca` command for the pilot server.** That wrapper always
sets ORCA_USER_DATA_PATH to the shared profile, even if you set another value. The
`pilot` function below calls the same program without the wrapper.

## 1. Record the current state

Use one bash terminal outside Orca for steps 1 to 4.

```sh
bash
umask 077
P="$HOME/.local/share/ghabs-pilot"
test -e "$P" && echo "STOP: $P already exists"
```

Continue only if that printed nothing.

```sh
mkdir -p "$P/home/.config/orca" "$P/home/.gemini/antigravity-cli" "$P/check"
systemctl --user show orca-web.service -p MainPID -p NRestarts -p ActiveEnterTimestamp > "$P/check/before"
orca environment list
ss -ltn 'sport = :6790'      # must list no listener
free -m                      # stop if less than 4000 MB is available
```

## 2. Define the clean environment

```sh
R="$HOME/.local/opt/orca-server-1.4.319-linux-arm64"
NODE=$(ls "$R"/runtimes/*/bin/node); echo "$NODE"      # must print exactly one path
CLEAN=(env -i "HOME=$P/home" "USER=$USER" "TERM=$TERM" LANG=C.UTF-8 SHELL=/bin/bash
  "PATH=/home/linuxbrew/.linuxbrew/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
  "ORCA_USER_DATA=$P/home/.config/orca" "ORCA_USER_DATA_PATH=$P/home/.config/orca"
  ORCA_TERMINAL_MEMORY_MAX=2G ORCA_TERMINAL_MEMORY_SWAP_MAX=0 DISABLE_AUTOUPDATER=1)
pilot() { "${CLEAN[@]}" "$NODE" "$R/orcad/out/cli/index.js" "$@"; }
"${CLEAN[@]}" env | cut -d= -f1     # must list no API key, token or pairing code
```

`env -i` drops every inherited variable, including API keys, ORCA_ENVIRONMENT and
ORCA_PAIRING_CODE.

## 3. Sign in

These sign-ins are separate from the shared ones. Do only the providers to be
tested.

```sh
printf '{"useG1Credits": false}\n' > "$P/home/.gemini/antigravity-cli/settings.json"
"${CLEAN[@]}" codex login --device-auth
"${CLEAN[@]}" codex login status
"${CLEAN[@]}" claude auth login --claudeai
"${CLEAN[@]}" claude auth status --text
"${CLEAN[@]}" agy login --no-browser
"${CLEAN[@]}" agy login --status
```

* Never use `codex login --with-api-key` or `claude auth login --console`. Both use
  paid API billing.
* Antigravity stores its sign-in in a desktop keyring when one is running, and that
  keyring is shared between HOMEs. None is installed today. Check with
  `busctl --user list | grep -i secret` and skip Antigravity if it prints anything.
* Do not add managed accounts with `orca account add`.

Then check the account pages:

* Codex: automatic credit top-up is off and no credits are left.
* Claude: usage credits are off.
* Antigravity: a personal Google account with the paid AI Pro plan, and AI credit
  overages are off.

Record the Codex and Antigravity answers in confirmations.json, as described in
[the pilot document](ghabs-pilot.md#providers).

## 4. Start the server

```sh
systemd-run --user --pty --collect --unit=ghabs-pilot-orca \
  -p MemoryMax=1500M -p MemorySwapMax=0 -p Restart=no \
  --working-directory="$R/orcad" \
  "${CLEAN[@]}" "$NODE" "$R/orcad/orcad-server.js" \
  --bind 127.0.0.1 --port 6790 --pairing-address 127.0.0.1 --refuse-public \
  --web-client-root "$R/orcad/renderer"
```

It runs in this terminal and prints a pairing link. Treat that link as a secret.
This is the same program as the live service, with another port, address and
profile. It does not restart by itself and does not start at boot.

Open a second bash terminal, set `P` as in step 1, repeat step 2, then run:

```sh
ss -ltn 'sport = :6790'      # must show 127.0.0.1:6790 only
pilot status
pilot account list
```

Open the printed browser link on this computer, or through
`ssh -L 6790:127.0.0.1:6790`. In the settings of the pilot server, check:

* `automaticAccountSwitching` is off. That is the default.
* `nativeChatAutoContinueAfterUsageLimit` is **off**. It is on by default and would
  resume interrupted work.

The CLI cannot read or change these settings, and their labels on the settings page
were not checked. If you cannot find both, stop.

## 5. Cap the agents' memory

The limit in step 4 covers only the server process. Terminals get the 2 GB limit
from step 2, but chat agents do not. Put one limit around all of them.

```sh
git clone "$HOME/git/ghabs/nexus-router" "$P/repo"
pilot repo add --path "$P/repo"
pilot terminal create --worktree "path:$P/repo"
units() { for e in $(grep -lsz -- "^HOME=$P/home$" /proc/[0-9]*/environ); do
  sed 's/^0:://' "${e%environ}cgroup" 2>/dev/null; done | sort -u; }
units
```

`units` lists the systemd path of every process that uses the pilot HOME. That
includes any terminal in which you are running a command from step 2. Take the
`orca_ptys_...slice` name from the output:

```sh
systemctl --user set-property --runtime <that slice> MemoryMax=2500M MemorySwapMax=0
systemctl --user show <that slice> -p MemoryMax -p MemorySwapMax
```

If no such slice is listed, stop. Run one worker at a time.

## 6. Pair it with the shared server

This adds one saved server that every bot can see and could use. Pair just before
the test and remove it straight after.

```sh
read -rs CODE      # paste the pairing link
orca environment add --name ghabs-pilot --pairing-code "$CODE"; unset CODE
orca environment show --environment ghabs-pilot --json
pilot worktree list --json
```

The address must be `ws://127.0.0.1:6790`. The adapter refuses any other. Copy the
server id and the worktree identity into the approval.

## 7. Check that nothing else changed

Do this after step 4, after step 6 and during removal.

```sh
systemctl --user show orca-web.service -p MainPID -p NRestarts -p ActiveEnterTimestamp | diff "$P/check/before" -
ss -ltn 'sport = :6768'
orca status
orca environment list
```

The first command must print nothing, port 6768 must still be listening, and the
list may differ from step 1 only by `ghabs-pilot` while it is paired.

## 8. Remove everything

In the second terminal:

```sh
orca environment rm --environment ghabs-pilot
"${CLEAN[@]}" codex logout
"${CLEAN[@]}" claude auth logout
"${CLEAN[@]}" agy logout
systemctl --user stop ghabs-pilot-orca.service
units
```

Stopping the server does not stop its daemon and agents. For each remaining unit
whose name starts with `orca-daemon-`, `orca-terminal-host-`, `orca_provider_` or
`orca_pty_`, run:

```sh
systemctl --user stop <unit>
```

The other bots' units use the same prefixes. Stop only the exact names that `units`
lists, and repeat until none is left. Run step 7 again, then:

```sh
echo "$P"          # must end in /.local/share/ghabs-pilot
rm -rf -- "$P"
unset -f pilot units
```

If a start was attempted, keep the approval and reservation directory. It is the
record that the attempt was used.

## Not tested

* Every command here that starts, signs in, pairs, limits or removes something.
* Whether Orca and the agents write only under the new HOME.
* Whether the memory limits hold, and whether 1500 MB is enough for the server.
* Whether `worker-start --on` works between two servers on one computer.
* Where the settings page shows the two settings in step 4.
