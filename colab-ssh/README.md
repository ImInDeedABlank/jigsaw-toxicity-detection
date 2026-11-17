# Colab over SSH

Colab gives you a VM with a GPU but only a notebook UI. This folder wires up a real
SSH server inside the Colab VM and exposes it through a **Cloudflare quick tunnel**, so
you can `ssh` in from this PC — or attach VS Code to it and edit/run files like a normal
remote box.

The original approach in [python-more/ssh_to_colab](https://github.com/python-more/ssh_to_colab)
uses the `colab_ssh` package (`pip install colab_ssh`, last release 2022). This does the
same thing with ~40 lines of plain Python, so there is no dependency on an unmaintained
package.

## One-time setup on this PC — already done

| Thing | Where |
| --- | --- |
| `cloudflared.exe` client | `D:\DL_Project\colab-ssh\bin\cloudflared.exe` |
| SSH key for Colab | `C:\Users\ammar\.ssh\colab_ed25519` (+ `.pub`) |
| SSH config block | `C:\Users\ammar\.ssh\config` under `# >>> colab-ssh >>>` |

The config block matches any `*.trycloudflare.com` host and routes it through
`cloudflared access ssh`, so you never have to edit it again:

```sshconfig
Host *.trycloudflare.com
    HostName %h
    User root
    Port 22
    IdentityFile C:\Users\ammar\.ssh\colab_ed25519
    IdentitiesOnly yes
    ProxyCommand D:\DL_Project\colab-ssh\bin\cloudflared.exe access ssh --hostname %h
    ServerAliveInterval 15
    ServerAliveCountMax 4
    StrictHostKeyChecking no
    UserKnownHostsFile \\.\NUL
```

## Every session

1. Open <https://colab.research.google.com>, create a notebook (or *File → Upload notebook*
   and pick `colab_ssh.ipynb`).
2. *Runtime → Change runtime type* → GPU if you need one.
3. Run the first cell. It prints something like:

   ```
   SSH host : sustained-approve-outer-superb.trycloudflare.com
   ```

4. Connect from PowerShell:

   ```powershell
   ssh sustained-approve-outer-superb.trycloudflare.com
   ```

   or in VS Code: install the **Remote - SSH** extension, `Ctrl+Shift+P` →
   *Remote-SSH: Connect to Host* → paste the hostname.

Leave the Colab tab open. The VM (and the tunnel) dies when the runtime disconnects, and
the next runtime gets a **new** hostname — re-run the cell and use the new one.

## Notes and troubleshooting

- **Nothing happens for ~10 s after connecting.** Cloudflare has to propagate DNS for the
  fresh hostname. If `ssh` prints `no such host`, wait a few seconds and retry.
- **`ssh: connect to host ... port 22: Connection refused`** — the tunnel process died.
  Re-run the setup cell (it kills stale processes first).
- **`Permission denied (publickey)`** — the key in `~/.ssh/colab_ed25519` doesn't match the
  one baked into the notebook cell. Either re-run the cell (it re-adds the key) or set
  `PASSWORD_AUTH = True` and a `PASSWORD` in the cell to fall back to password login.
- **Runtime recycles after ~90 min idle / 12 h max.** Colab is not a place for week-long
  training jobs; checkpoints on Drive are your friend.
- **Security:** anyone who learns the `*.trycloudflare.com` hostname can reach port 22, so
  the setup cell uses key-only auth (`PubkeyAuthentication yes`,
  `PasswordAuthentication no`). Don't switch to a 2-character password like the original
  notebook does.
- `bin\cloudflared.exe` is ~55 MB and only used by the ProxyCommand above. If it goes
  missing, re-download it from the
  [cloudflared releases page](https://github.com/cloudflare/cloudflared/releases/latest)
  (`cloudflared-windows-amd64.exe`) and keep the same path.
