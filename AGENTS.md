# For coding agents

Read [docs/pitfalls.md](docs/pitfalls.md) before you prepare a flight or change anything that flies: `sim/scripts/fly_policy.py`, `sim/stampfly_fpv/runner.py`, the filters, `firmware/app`. Go through its list "Before a flight" point by point and say what you checked. **Do all of it before you ask for the approval. After the approval there is one command, and the vehicle is in the air within a second or two.** No look at pictures, no loading, no waiting for links in between.

- What you ask of the pilot comes in this order and no other: room ready; battery into the vehicle; vehicle to its mark; step away and approve. That approval is the pilot's only message. Do not ask for a report in between ("is it in place?"): the tool checks the links by itself and takes off or refuses at once.
- Read "Asking something of the pilot" in the same file before every message to the pilot. First answer after a landing: may the battery come out, its voltage, what happened.
- A real flight needs the pilot's approval every time. A charged battery gives about one try: do not ask for a flight to learn what a recording can tell.
- Before you say that something is removed or mended, name the code path that today's command line takes, and show that the change is in it.
- After a failed flight: say what happened first, then put it beside all earlier ones (`sim/scripts/flight_table.py`), then analyse, then a test that fails, then the change, then a line in `docs/pitfalls.md` and `docs/pitfalls.ja.md`.
- Every flight goes into `docs/sim/flight-log.md` and `docs/sim/flight-log.ja.md`, the failed ones too.
- Tests: `cd sim && JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests`, `make -C firmware/app/test test`. After a change under `firmware/`, run `sim/sils_app/build.sh` before you believe a simulated flight.
