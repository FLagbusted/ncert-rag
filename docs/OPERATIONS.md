# Run NCERT RAG at school

## Serve on the school network

After setup, run one server on the school’s host computer. For use on that computer, run `./rag serve --tenant school`. To serve the staffroom LAN, bind to all interfaces and keep TCP port 8000 on the school network. Teacher access is account-free. [Setup guide](SETUP.md)

```sh
./rag serve --tenant school --host 0.0.0.0
```

On Windows, run `powershell -ExecutionPolicy Bypass -File rag.ps1 serve --tenant school --host 0.0.0.0`. Find the host’s LAN address with `hostname -I` on Linux or `ipconfig` on Windows. Teachers open `http://SERVER-IP:8000/` from a browser on the same network. If the host firewall blocks access, allow inbound TCP 8000 from the school network.

The server opens port 8000 after it loads the index and embedder. Before a lesson, check `/health`, ask a question with a known answer, verify its citation and download a worksheet.

## Make a worksheet

Open the teacher page, choose the class, subject and medium, and ask a question. Click **See page** to check the source. Select **Add to worksheet** on the response, then open **Worksheet** to edit it. Choose how many writing lines to leave and whether to include the answer key. **Download PDF** puts the questions first and starts the answer key on a separate page. The worksheet draft is stored in the browser. [Screencasts](demo/README.md) · [Data storage record](../reports/data-protection-record.md)

## Start at boot on Linux

Copy the supplied systemd user service from the repository. If the repository is outside `~/rag/ncert-rag`, edit `WorkingDirectory` and `ExecStart` in the copied unit before enabling it. [Service file](../deploy/ncert-rag.service) · [systemctl manual](https://www.freedesktop.org/software/systemd/man/256/systemctl.html)

```sh
mkdir -p ~/.config/systemd/user
cp deploy/ncert-rag.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ncert-rag
```

To let the service start at boot before anyone logs in, enable lingering for the account running the service. [loginctl manual](https://www.freedesktop.org/software/systemd/man/256/loginctl.html)

```sh
sudo loginctl enable-linger "$USER"
```

Check the process, its recent logs and the index health after a restart.

```sh
systemctl --user status ncert-rag
journalctl --user -u ncert-rag -n 50
curl -fsS http://localhost:8000/health
```

## Review flagged answers and missing topics

Read the reports from the host terminal. The optional `/admin` page also shows the reports, index age, chunk and figure counts, and log sizes. It can archive the report logs to `outputs/` and clear the active copies. [Data storage record](../reports/data-protection-record.md)

```sh
./rag coverage --tenant school
./rag flags --tenant school
```

To turn on `/admin`, generate the shared secret and save it securely. The command displays it once and stores its hash. If you lose it, run `./rag admin-secret --tenant school --rotate`. Use HTTPS for browser administration, since plain HTTP exposes the secret to anyone who can intercept the traffic. Set `--origin` to the exact URL used by the admin browser. [Admin authentication design](../reports/Offline%20school%20server%20auth%20design.md)

For example, with an HTTPS reverse proxy on the same host and configured for `ncert.school.example`, start the service using its default loopback binding.

```sh
./rag admin-secret --tenant school
./rag serve --tenant school --admin --origin https://ncert.school.example
```

## Use the CLI or HTTP API

```sh
./rag ask --tenant school --class 10 --subject science --medium english \
  'How do guard cells open and close stomata?'
./rag paper --tenant school --blueprint config/blueprints/class10_unit_test.yaml --chapters 6 7
```

Use `--save-figures DIR` on `ask` to export textbook diagrams. Run `./rag COMMAND --help` for the supported flags. Run the same commands with `rag.ps1` on Windows. [CLI commands](../src/ncert_rag/cli.py) · [Question bank](../question_bank/README.md) · [Evaluation guide](../eval/README.md)

The HTTP server provides `GET /health`, `POST /ask`, `GET /page`, `GET /figure` and `POST /worksheet.pdf`. [Request handling and parameters](../src/ncert_rag/serve.py)
