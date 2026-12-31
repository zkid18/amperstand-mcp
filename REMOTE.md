# Remote server: the vault in every Claude app

`amperstand-mcp-remote` serves the same read-only tools as the stdio server over HTTPS, so
claude.ai, the mobile apps, Cowork and Claude Desktop can use the vault with your computer off.

```
Claude  --HTTPS + sign-in-->  Caddy  -->  amperstand-mcp-remote 127.0.0.1:8766  -->  vault 127.0.0.1:8765
                              └──────────────── all on the vault's server ────────────────┘
```

It runs on the vault's own server, so the vault's API key never leaves that machine. Claude signs
in with OAuth instead: a page asks for a connector password before anyone gets a token.

## Install

You need the systemd install of the vault (`deploy/bootstrap.sh` in amperstand-core), root on that
server, and a domain. The examples use `vault.example.com`.

**1. Point a name at the server.** At your domain's DNS provider, add an `A` record: name `vault`,
value your server's IPv4 address. Nothing else on the domain changes.

**2. Copy the zip over and run the installer.** On your computer, with your server's address for
`SERVER`:

```bash
scp ampersand-connector.zip root@SERVER:
ssh -t root@SERVER 'python3 -m zipfile -e ampersand-connector.zip . && bash ampersand-connector/deploy/install-remote.sh vault.example.com'
```

If you log in as another user, put `sudo` before `bash`.

It checks everything first and stops, with nothing changed, if the DNS record isn't there yet. At
the end it shows a **connector password** once. Save it in your password manager. Don't paste it
into a chat.

**3. Add it to Claude.** In Claude's settings, open the connectors page (Claude Duet: **Settings >
Plugins**, or **Connections**), choose **Add custom connector** and enter:

- Name: `Amperstand`
- Address: `https://vault.example.com/mcp`
- Sign-in, if it asks: OAuth, with Claude's client (CIMD) or automatic registration (DCR). Leave
  client id and secret empty.

Choose **Connect**, type the connector password on the page that opens, and press **Allow**. Then
ask Claude "What did I save to my vault this week?"

## What changes on the server

| Where | What |
| --- | --- |
| `/opt/amperstand-mcp/` | The program, in its own Python environment |
| `/etc/amperstand-mcp/env` | Password and signing secret, readable by root only |
| `/var/lib/amperstand-mcp/` | Which sign-ins are active. No vault content |
| `amperstand-mcp.service` | The service, under its own user, with no access to the vault's files. It gets the API key from the vault's settings file |
| `/etc/caddy/amperstand-mcp.caddy` | The HTTPS site, imported from `/etc/caddy/Caddyfile` (backup beside it) |

The vault's data, API key and current `http://` address stay as they are. The new name also serves
the vault's web UI and API over HTTPS, still behind the API key. Use it in your other clients
(`AMPERSTAND_URL=https://vault.example.com`): over `http://` they send the key unencrypted. Once
they've all moved, consider rotating the key, since it has travelled that way until now.

## Security

- **Read-only.** The tools can only search, list and read. A test checks every request they make.
- **Sign-ins go only to Claude.** Redirects are limited to Claude's callback, and to this computer
  for Claude Code. PKCE is required and codes work once.
- **Short-lived access.** Access tokens last one hour. Refresh tokens change on every use, and a
  reused old one ends that sign-in. Unused sign-ins end after 30 days.
- **Guessing.** The password is 128 random bits. Ten wrong tries lock the page for ten minutes.
- Saved articles are other people's text, and Claude reads them. An article can contain words
  meant to steer an AI, so be careful about pairing the vault with connectors that send or delete.

## Look after it

| To | Run on the server |
| --- | --- |
| See logs | `sudo journalctl -u amperstand-mcp -n 50` |
| See the password again | `sudo grep PASSWORD /etc/amperstand-mcp/env` |
| Sign everyone out | `sudo systemctl stop amperstand-mcp && sudo rm /var/lib/amperstand-mcp/grants.db && sudo systemctl start amperstand-mcp` |
| Use a new API key after rotating it | `sudo systemctl restart amperstand-mcp` |
| Update | Copy the new version over and run the installer again |
| Take it offline | Delete the `import /etc/caddy/amperstand-mcp.caddy` line from `/etc/caddy/Caddyfile`, then `sudo systemctl reload caddy && sudo systemctl disable --now amperstand-mcp` |

## Development

`src/amperstand_mcp/remote.py` is the app, `oauth.py` the sign-in. `tests/test_remote.py` runs the
whole flow against a real HTTP server, with the vault faked behind it.
