# Separate Orca server for the Ghabs pilot

**Nobody has run this guide.** Its options were checked against the installed help
and code of Orca 1.4.319, Codex 0.180.0, systemd 259, useradd and nft on
2026-12-25. It covers a first run with Codex only. The owner runs every step by
hand, only for the test. Stop at the first unexpected result.

The pilot server runs as its own Linux user, `ghabs-pilot`. A separate HOME alone
is no protection: a program running as `ubuntu` can still read the real home and
its SSH keys, and can stop orca-web.

**Do not use the plain `orca` command for the pilot server.** That wrapper always
uses the shared profile, even if you set ORCA_USER_DATA_PATH. The `pilot` function
below calls the same program without the wrapper.

## 1. Record the current state

Use one bash terminal outside Orca for steps 1 to 6, logged in as `ubuntu`.

```sh
bash
umask 077
P=/var/lib/ghabs-pilot
O=/opt/ghabs-pilot
S="$HOME/.local/state/ghabs-pilot"
getent passwd ghabs-pilot; ls -d "$P" "$O" "$S" /etc/ghabs-pilot; sudo nft list table inet ghabs_pilot
```

None of these may exist yet. If one does, stop.

```sh
mkdir -p "$S/check"
systemctl --user show orca-web.service -p MainPID -p NRestarts -p ActiveEnterTimestamp > "$S/check/before"
orca environment list
ss -ltn 'sport = :6790'      # must list no listener
free -m                      # "available" must be at least 6000
```

The pilot may use up to 4000 MB, which leaves about 2000 MB for the live services.
On 2026-12-25 only about 4500 MB was available, so this check would have stopped
the test. If 6000 MB is never free, use `MemoryMax=2500M` in step 6 and require
4500 MB here. That may be too little for Orca and an agent.

`$S` keeps the approval, the confirmations and the reservations. The pilot user
cannot read it, and removal does not delete it.

## 2. Create the user and its programs

```sh
sudo useradd --system --user-group --create-home --home-dir "$P" --shell /usr/sbin/nologin ghabs-pilot
sudo chmod 0700 "$P"
ID=$(id -u ghabs-pilot)
id ghabs-pilot               # must show only the group ghabs-pilot
sudo -l -U ghabs-pilot       # must say that this user may not run sudo
```

The user has no password, no login shell and no sudo. Do not add it to any group.
The groups `docker`, `lxd`, `sudo` and `ubuntu` would each open the real home to it.
Do not run `loginctl enable-linger` for it: without that, Orca keeps its terminals
and agents inside the server's own service, where the limits of step 6 apply.

Copy the programs, so that the pilot needs nothing from the real home and cannot
change them:

```sh
sudo install -d -m 0755 "$O"
sudo cp -r "$HOME/.local/opt/orca-server-1.4.319-linux-arm64" "$O/orca"
sudo cp -r /home/linuxbrew/.linuxbrew/Caskroom/codex/0.180.0 "$O/codex"
sudo cp src/ghabs_pilot_usage.py "$O/"       # from the reviewed checkout
sudo chown -R root:root "$O"
sudo chmod -R u=rwX,go=rX "$O"
NODE=$(ls "$O"/orca/runtimes/*/bin/node); echo "$NODE"      # must print exactly one path
```

Define how commands run as this user:

```sh
CLEAN=(/usr/bin/env -i "HOME=$P" USER=ghabs-pilot LOGNAME=ghabs-pilot "TERM=$TERM" LANG=C.UTF-8
  SHELL=/bin/bash "PATH=$O/codex/bin:/usr/bin:/bin"
  "ORCA_USER_DATA=$P/.config/orca" "ORCA_USER_DATA_PATH=$P/.config/orca")
aspilot() { (cd / && sudo -u ghabs-pilot -- "${CLEAN[@]}" "$@"); }
pilot() { aspilot "$NODE" "$O/orca/orcad/out/cli/index.js" "$@"; }
aspilot env | cut -d= -f1    # must list no API key, token, base URL or pairing code
```

## 3. Close the local ports

Many live services listen on 127.0.0.1, some without a password. A Linux user can
reach all of them by default. This separate firewall table applies to the pilot
user only and does not touch existing rules.

```sh
BUSY=$(ss -ltnH | awk '{n = split($4, a, ":"); if (a[n] > 32767) print a[n]}' | sort -un | paste -sd,)
cat > "$S/check/firewall" <<EOF
table inet ghabs_pilot {
  chain output {
    type filter hook output priority filter; policy accept;
    meta skuid != $ID accept
    ct state established,related accept
    oifname "lo" ip daddr 127.0.0.53 meta l4proto { tcp, udp } th dport 53 accept
    oifname "lo" tcp dport 6790 accept
    oifname "lo" meta l4proto { tcp, udp } th dport { 1-32767${BUSY:+, $BUSY} } reject
    ip daddr { 10.0.0.0/8, 100.64.0.0/10, 169.254.0.0/16, 172.16.0.0/12, 192.168.0.0/16 } reject
    ip6 daddr { fc00::/7, fe80::/10 } reject
  }
}
EOF
sudo nft -c -f "$S/check/firewall" && sudo nft -f "$S/check/firewall"
sudo nft list table inet ghabs_pilot
```

It allows name lookups, port 6790 and the public internet. It blocks the live
services, Docker containers, the Tailscale network and the cloud provider's
metadata address. High ports that are free now stay open, because Orca uses such
ports for itself. The table is gone after a reboot, so repeat this step then.

## 4. Check what the pilot user can reach

```sh
for f in "$HOME" "$HOME/.ssh" "$HOME/.config/orca" /run/user/1001 "$S"; do
  aspilot ls "$f" >/dev/null 2>&1 && echo "STOP: can read $f"; done
aspilot test -w /var/run/docker.sock && echo "STOP: can control Docker"
ss -ltnH | awk '{print $4}' | sed 's/%lo//' | while read -r a; do
  h=${a%:*}; h=${h#[}; h=${h%]}; [ "$h" = 0.0.0.0 ] && h=127.0.0.1; [ "$h" = "::" ] && h=::1
  aspilot timeout 2 bash -c "exec 3<>'/dev/tcp/$h/${a##*:}'" </dev/null 2>/dev/null && echo "open: $a"; done
aspilot find /etc /opt /srv /var/lib /var/www -xdev -type f -readable \
  \( -name '*.env' -o -name '.env*' -o -name '*.key' -o -iname '*secret*' -o -iname '*credential*' \) 2>/dev/null
```

The first part must print nothing. The port check may print only the name lookup
address `127.0.0.53:53`. The last command prints file names only. Look through
them for anything private. Library files are expected.

**What remains open even when all checks pass:**

* The worker runs as the same user as the pilot server. It can read the pilot's own
  Codex sign-in, the pilot server's keys and settings, and the copied repository.
* It can read files that everyone on this computer may read, such as most of `/etc`
  and `/opt`. Step 6 hides `/home`, `/tmp`, `/var/tmp` and other users' processes
  from the server and its agents. Commands started with `aspilot` do see these
  processes, including any secret on their command line.
* It can reach the public internet, including this computer's own public web pages,
  and could send there what it can read.
* Live programs that open a new high port after step 3 are reachable on it.
* A flaw in the Linux kernel, Orca or Codex could break this separation. It is
  not a virtual machine.
* Through the pairing of step 7, the pilot server can send results and messages to
  the shared server. Treat them as text from an untrusted agent.

## 5. Set up Codex and the repository

```sh
aspilot mkdir -p "$P/.codex" "$P/.config/orca"
printf '%s\n' 'forced_login_method = "chatgpt"' 'sandbox_mode = "read-only"' 'approval_policy = "on-request"' |
  aspilot tee "$P/.codex/config.toml"
aspilot codex login --device-auth
aspilot codex login status   # must say ChatGPT
```

Never use `codex login --with-api-key`, and do not add managed accounts with
`orca account add`: Orca then uses another Codex folder without this config.

On the account page, check that automatic credit top-up is off and that no credits
and no individual spending limit are set.

Tell the usage reader which account to expect. The file belongs to root, so a worker
cannot change it:

```sh
sudo install -d -m 0750 -o root -g ghabs-pilot /etc/ghabs-pilot
read -rp "Email of the ChatGPT account: " EMAIL
printf '{"openai-codex": {"account_alias": "first", "email": "%s"}}\n' "$EMAIL" |
  sudo tee /etc/ghabs-pilot/accounts.json > /dev/null; unset EMAIL
sudo chown root:ghabs-pilot /etc/ghabs-pilot/accounts.json
sudo chmod 0640 /etc/ghabs-pilot/accounts.json
```

Then read the allowance once. This is the first real usage read. It asks OpenAI for
the account, the limits and the model list, and starts no agent work:

```sh
(cd / && sudo -n -u ghabs-pilot -- /usr/bin/env -i "HOME=$P" PATH=/usr/bin:/bin LANG=C.UTF-8 \
  /usr/bin/python3 -I "$O/ghabs_pilot_usage.py" openai-codex first MODEL)      # the exact model id
```

It must print one line with `"status": "included"`. With `stopped`, the reason code
says what is missing. Do not work around it. If `sudo -n` asks for a password, the
supervisor cannot use the reader either.

```sh
T=$(mktemp -d /var/tmp/ghabs-pilot.XXXXXX)
git clone --depth 1 --branch main "file://$HOME/git/ghabs/nexus-router" "$T/repo"
git -C "$T/repo" remote remove origin
tar -C "$T" -c repo | aspilot tar -C "$P" -x
rm -rf -- "$T"
aspilot git -C "$P/repo" remote -v      # must print nothing
```

## 6. Start the server

```sh
sudo systemd-run --pty --collect --unit=ghabs-pilot-orca --uid=ghabs-pilot --gid=ghabs-pilot \
  -p MemoryMax=4000M -p MemorySwapMax=0 -p TasksMax=1024 -p OOMScoreAdjust=500 -p Restart=no \
  -p NoNewPrivileges=yes -p ProtectHome=yes -p PrivateTmp=yes -p ProtectProc=invisible \
  --working-directory="$O/orca/orcad" \
  "${CLEAN[@]}" "$NODE" "$O/orca/orcad/orcad-server.js" \
  --bind 127.0.0.1 --port 6790 --pairing-address 127.0.0.1 --refuse-public \
  --web-client-root "$O/orca/orcad/renderer"
```

It runs in this terminal and prints an access link and a browser link. Treat both
as secrets. It does not restart by itself and does not start at boot.

**A link may work only once.** Use the printed browser link for the settings below.
For step 7, get a second link in the other terminal with
`pilot pair --address 127.0.0.1 --rotate`. Devices that are already paired keep
their access.

Open a second bash terminal, set `P`, `O`, `S`, `ID`, `NODE`, `CLEAN` and the two
functions as above, then run:

```sh
ss -ltn 'sport = :6790'      # must show 127.0.0.1:6790 only
pilot status
pilot account list           # must list no managed account
systemctl show ghabs-pilot-orca.service -p MemoryMax -p MemoryCurrent -p TasksMax
ps -u ghabs-pilot -o pid,cgroup:80,comm      # every line must name ghabs-pilot-orca.service
```

If a process is outside that service, the memory limit does not cover it. Stop.

Open the browser link on this computer, or through
`ssh -L 6790:127.0.0.1:6790`. **A new profile starts agents with full access.** In
the settings of the pilot server, not of the shared one, set:

| Setting on the page | Value | Name in confirmations.json |
|---|---|---|
| Agents, Permissions | Ask for approval | agentPermissionDefault: "ask" |
| Agents, each single agent | Same as all agents | agentPermissionOverrides: {} |
| Permissions for new chats | Ask for approval | nativeChatPermissionMode: "ask" |
| Resume running chats on restart | off | nativeChatResumeWorkOnRestart: false |
| Resume chats when usage limits reset | off | nativeChatAutoContinueAfterUsageLimit: false |
| Switch accounts automatically | off | automaticAccountSwitching: false |

For Codex, "Ask for approval" means a read-only sandbox in which every change,
network use or other exception needs a click on the pilot server. That includes the
worker's own final report. The names come from Orca's code. Whether a browser may
change all of them was not checked. If you cannot find or change one, stop.

Then reload the page, check all six again and record them in
`$S/confirmations.json`, as described in [the pilot document](ghabs-pilot.md#providers).
Nothing measures them: Orca has no command that shows settings.

```sh
pilot repo add --path "$P/repo"
pilot worktree list --json
```

## 7. Pair it with the shared server

This adds one saved server that every bot can see and could use. Pair just before
the test and remove it straight after.

```sh
pilot pair --address 127.0.0.1 --rotate      # prints a new link
read -rs CODE                                # paste the link
orca environment add --name ghabs-pilot --pairing-code "$CODE"; unset CODE
orca environment show --environment ghabs-pilot --json
```

The address must be `ws://127.0.0.1:6790`. The adapter refuses any other. Copy the
server id and the worktree identity into the approval. Do not add
`--grant-desktop-control`.

## 8. Check that nothing else changed

Do this after step 6, after step 7 and during removal.

```sh
systemctl --user show orca-web.service -p MainPID -p NRestarts -p ActiveEnterTimestamp | diff "$S/check/before" -
ss -ltn 'sport = :6768'
orca status
orca environment list
free -m
```

The first command must print nothing, port 6768 must still be listening, and the
list may differ from step 1 only by `ghabs-pilot` while it is paired. Stop the
pilot server if less than 1500 MB is available.

## 9. Remove everything

In the second terminal:

```sh
orca environment rm --environment ghabs-pilot
aspilot codex logout
sudo systemctl stop ghabs-pilot-orca.service
ps -u ghabs-pilot -o pid,args            # must list nothing
```

If a process is left, end it with `sudo pkill -KILL -u ghabs-pilot` and look again.
Continue only when none is left: the firewall must outlive the last process.

```sh
sudo userdel --remove ghabs-pilot        # also deletes /var/lib/ghabs-pilot
sudo nft delete table inet ghabs_pilot
sudo rm -rf -- /opt/ghabs-pilot /etc/ghabs-pilot
sudo find / -xdev -uid "$ID" 2>/dev/null           # must print nothing
getent passwd ghabs-pilot; getent group ghabs-pilot; ls -d "$P" "$O" /etc/ghabs-pilot
```

The last line must find nothing. Run step 8 again, then
`unset -f aspilot pilot`. On the Codex account page, also sign out the pilot's
device if it is still listed.

Keep `$S`. If a start was attempted, it is the only record that the attempt was
used. It lies outside everything that is deleted here.

## Not tested

* Every command here that needs sudo, starts, signs in, pairs, limits or removes
  something. The firewall rules were not loaded, not even as a trial.
* Whether Orca works without a user service manager and with the protections of
  step 6. Its code says that it then keeps terminals inside the service.
* Whether Codex's own sandbox works inside that service. If its commands fail with
  a sandbox error, stop. Do not switch the sandbox off.
* The usage reader against the real Codex program or a real account.
* Whether 4000 MB is enough, and how the browser client shows the settings.
* Whether `worker-start --on` works between two servers on one computer.
