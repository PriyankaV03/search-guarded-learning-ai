## Software versions

| Package / item | Version |
|---|---|
| Python | 3.14.6 |
| highway-env | 1.12.1 |
| gymnasium | 1.4.0 |
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| OS / setup | Windows, VS Code, virtual environment `.venv` |

- Full pinned list: `requirements-lock.txt` (regenerate with `pip freeze` after any install).
- Direct dependencies: `requirements.txt`.
- All environment facts in these notes are verified for the versions above.

---

## Bug fixed: short vehicle ids clashed (Nov 15, 2026)

- **What:** `get_snapshot` used `id(vehicle) % 1000` as the car id, to match cars across time steps.
- **Problem:** in CPython, ids are memory addresses; on my machine they were
  multiples of 16, so `% 1000` gives only 125 possible values (multiples of 8).
  Two different cars can get the same short id.
- **Evidence:** seed 1000, step 0: 51 vehicles, only 50 unique short ids.
- **Impact:** the prediction test (Step 3.2) could match the wrong cars and report
  wrong errors. Caught before any results depended on it.
- **Fix:** store the full `id(vehicle)` for matching; short ids for display only.
- **Verified:** 51/51 unique ids over all vehicles; 4/4 in the snapshot.
- **Rule:** the full `id()` is unique only among objects that exist at the same time,
  so it is a valid key **within one episode**, never across episodes or runs.
- **Lesson:** test uniqueness assumptions with a quick check instead of assuming them.

---

## Vehicles are not removed during a highway-v0 episode

- **Source check (done):** in the highway-env source (docs site, v1.12.x),
  `AbstractEnv.step/_simulate`, `HighwayEnv`, `Road.act/step` and `Vehicle.step`
  never remove vehicles from `road.vehicles`; vehicles are only added at reset.
- Crashed vehicles stay on the road and brake to a stop.
- **Not checked:** `IDMVehicle` behaviour code.
- **Caution:** other environments differ. The intersection environment removes and
  spawns vehicles during an episode. `env.simplify()` drops distant vehicles
  (in a copy only).
- **Runtime check: PENDING.** Same set of 51 ids at reset and after every step,
  on seed 1000 and dev seed ___. Change to "verified on 1.12.1" once it passes.

---

## Seeds

- Test seeds: 1000–1099 (final evaluation only).
- Development seeds: 600–699 (debugging, prediction test, tuning).
- Training seeds: from 100000 (or seed once and let the generator continue).
- Note: seed 1000 was used for early diagnostics (Car C crash, prediction test);
  results are being re-checked on dev seeds so design choices don't depend on one test episode.