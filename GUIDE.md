# Getting Over It agent: user guide

A reference sheet for the BepInEx mod (`mod.cs`) and the Python DQN agent (`agent/`).
Design notes and the reward are in [agent/README.md](agent/README.md); this guide is about using it.

**Contents:** [Mod hotkeys](#1-mod-hotkeys) ·
[Mod config](#2-mod-config-options) ·
[File protocol](#3-file-protocol-statetxt-and-commandtxt) ·
[Windows setup](#4-windows-setup) ·
[Recording sections](#5-recording-sections) ·
[Training](#6-training) ·
[Evaluating](#7-evaluating-and-the-random-baseline) ·
[Where results go](#8-where-results-are-saved) ·
[Troubleshooting](#9-troubleshooting) ·
[Cheat sheet](#10-cheat-sheet)

---

## 1. Mod hotkeys

A strip of controls is always drawn in the top-left corner of the game:

```
[F1] Timer  [F2] Reset  [F3] Fly (OFF)  [F5] Save Pos  [F6] Load Pos  [F7] Log bodies  [F8] Pause agent
```

Most hotkeys only write a line to the **BepInEx log** (`<game>\BepInEx\LogOutput.log`, or the
BepInEx console window if you have it turned on). The only things that change on screen are the
`Fly (ON/OFF)` text and the red pause banner.

| Key | What it does | What you see |
|---|---|---|
| **F3** | Toggles fly mode. Turns gravity off for every player body and zeroes all velocities (on toggle in both directions). While flying, **W/A/S/D** or the **arrow keys** move the whole player, and holding **Left Shift** moves 3x faster. Use it to get the pot to a checkpoint. | Strip shows `Fly (ON)` / `Fly (OFF)`. Log: `Fly Mode: ON` / `Fly Mode: OFF`. |
| **F5** | Saves the position and rotation of every player body to a single **in-memory** checkpoint. | Log: `Checkpoint saved!` |
| **F6** | Teleports back to the F5 checkpoint and zeroes all velocities. Does nothing until F5 has been pressed in this game session. | Log: `Checkpoint loaded!` |
| **F7** | Prints the list of player `Rigidbody2D` bodies (index, name, mass, position), the shoulder hinge, and which body indices the mod is using for the pot. The same list is printed once when the player is first found. | Log only, for example `Body[1] name='...' mass=... pos=(...)` and `Using pot body 1 ('Player'), pot spin body 1, tip=True, cursor=True, hammerCollider=True`. |
| **F8** | Pauses or resumes the agent. Pausing sets `Time.timeScale = 0`, so the game is frozen mid-episode, and Python sends no mouse input until you resume. | Red banner `AGENT PAUSED (F8 to resume)`. Log: `Agent paused` / `Agent resumed`. Python prints `[agent] paused (F8), sending no input` / `[agent] resumed`. |
| **Escape** | The game's own menu. It pauses the game with `Time.timeScale = 0`, and the mod now keeps it at 0 for as long as the menu is open and reports `paused = 3`, so Python sends no mouse input. Escape again (or the menu's resume) carries on with the same episode. | The game's menu, plus the red banner `AGENT PAUSED (game menu open, Escape to resume)`. Log: `Game menu opened, Time.timeScale = 0` / `Game menu closed, ...`. Python prints `[agent] paused (game menu open (Escape)), sending no input`. |

Things to know:

- **F1 and F2 do nothing.** They are listed on the strip but the mod has no code for them.
- **F5/F6 and the agent's slots are separate.** F5 keeps one checkpoint in memory, and it is
  lost when the game closes. The agent's section starts are named slots saved through
  `command.txt` and written to disk (see [section 3](#3-file-protocol-statetxt-and-commandtxt)).
  F6 never loads an agent slot.
- **Auto-pause:** when the game window loses focus, the mod pauses the same way as F8 and shows
  `AGENT PAUSED (resumes when the game window is focused)`. It resumes **1 second after** you
  click back into the game. Turn this off with `AutoPauseOnFocusLoss` (section 2).
- **Escape menu:** the game pauses for its menu only through `Time.timeScale = 0`. While the
  menu is open the mod holds the time scale at 0 (even if an F8 or focus pause ends) and reports
  `paused = 3`, and when the menu closes it restores its own pause if one is still on. If something
  else unpauses the game under the menu, the log says `Time.timeScale was ... with the game menu
  open; set back to 0`. This only applies in the game scene (`Mian`) once the player exists, because
  the title screen uses the same menu object as its main menu. `MenuPause = false` (section 2)
  turns it off.
- The mod also forces the game's **trackpad mode** on (relative mouse input), which the agent
  relies on, and keeps the mouse cursor visible and unlocked.

## 2. Mod config options

BepInEx writes the config file the first time the game starts with the mod:
`<game>\BepInEx\config\com.yourname.goi.timercheckpoint.cfg`. Edit it with the game closed,
then start the game again. All options are in the `[AgentIO]` section.

| Option | Default | What it does |
|---|---|---|
| `Directory` | `<game folder>\agent_io` | Folder for `state.txt`, `command.txt` and `slots\`. Python must use the same folder (`GOI_IO_DIR` or `--io-dir`). The mod logs `Agent I/O folder: ...` at startup. |
| `PotBody` | `-1` (auto) | Which entry of the F7 body list is the pot, for position and velocity. Auto picks the body the game's own `PotSounds` script uses for the pot (body 1, `'Player'`, on your machine), and falls back to 1. |
| `PotSpinBody` | `-1` (same as pot) | Which body gives the pot angular velocity. Auto uses the pot body itself, which is where the game's own `PotSounds` reads the pot's spin. |
| `PotClearStep` | `0.1` | `resetat` nudge step: if the pot overlaps terrain, the whole player moves up by this much and tries again, up to 40 times. |
| `LockCursor` | `false` | **Experimental.** Lock the cursor (hidden, held at the window center, so there is no screen edge) while the agent runs. It is unlocked and visible while the game menu is open, while paused (F8 or focus) and when the window isn't focused. `false` keeps the original always-unlocked, always-visible cursor. |
| `EdgeMarginFraction` | `0.05` | Diagnostics only: the cursor counts as near an edge within this fraction of the screen size. |
| `MenuPause` | `true` | Treat the game's Escape menu as an agent pause (`paused = 3`, time scale held at 0). Only counts in the game scene once the player is loaded, never on the title screen. Set `false` if it ever gets in the way; F8 and focus pause still work. |
| `AutoPauseOnFocusLoss` | `true` | Freeze the game when its window loses focus, resume 1 s after it gets focus back. |

**Pot body:** F7 showed body 1 = `'Player'` (the pot) and body 2 = `'Hub'` (the arm pivot).
Auto mode picks body 1 for both position and spin (the game's own `PotSounds` script reads the
pot's spin from the pot body), so no config change is needed. To override, set `PotBody` /
`PotSpinBody` to an index from the F7 list. The old `PotBodyIndex` / `PotSpinBodyIndex` keys are
ignored and can be deleted from the `.cfg`.

With `AutoPauseOnFocusLoss = false` the game keeps running when unfocused, but `state.txt`
still reports `paused = 2`, so Python still waits and sends no input. No banner is shown in
that case.

## 3. File protocol: state.txt and command.txt

Both files live in the I/O folder. You never need to write them by hand, but this is what
they mean if you are debugging.

### state.txt (mod to Python)

Rewritten every frame as one line, world units, `.` as the decimal point:

```
v5,frame,time,potX,potY,potVx,potVy,potAngVel,hammerDx,hammerDy,targetDx,targetDy,hammerContact,potContact,lastCmdSeq,lastCmdOk,paused,deaths,dying
```

| Field | Meaning |
|---|---|
| `v5` | Format version. Python ignores lines with another version (an old mod DLL). |
| `frame`, `time` | Unity frame counter and game time (`Time.time`, stops while paused). |
| `potX..potAngVel` | Pot position, velocity, angular velocity (degrees/s). |
| `hammerDx, hammerDy` | Hammer head (`PlayerControl.tip`) relative to the pot. `NaN` if not found. |
| `targetDx, targetDy` | Where the game is pulling the hammer (`PlayerControl.fakeCursor`), relative to the pot. `NaN` if not found. |
| `hammerContact` | 1 if the hammer touches non-player geometry, 0 if not, -1 unknown. |
| `potContact` | 1 if the pot is touching something (`PlayerSounds.isTouching`), 0 if not, -1 unknown. |
| `lastCmdSeq` | Sequence number of the last command the mod ran. |
| `lastCmdOk` | 1 if that command worked, 0 if it failed. |
| `paused` | 0 running, 1 paused with F8, 2 game window not focused, 3 the game's Escape menu is open. Python treats any nonzero value as paused. |
| `deaths` | Real deaths since the game started (touching the water by the start; the game's `RestartOnContact` script). The log also prints `Player died (death #N)`. |
| `dying` | 1 during the ~1 s between touching the water and the game putting the player back at the game start, 0 otherwise. |

To peek at it: `type "%GOI_IO_DIR%\state.txt"` (cmd) or `Get-Content "$env:GOI_IO_DIR\state.txt"` (PowerShell).

### command.txt (Python to mod)

One line: `<seq>,<command>[,<args>]`. The mod runs a command once, when `seq` is higher than
the last one it ran, then echoes `seq` back as `lastCmdSeq` with `lastCmdOk`.

| Command | Effect | Fails (`lastCmdOk = 0`) when |
|---|---|---|
| `save,<slot>` | Stores every body's position and rotation under `<slot>`, in memory and in `agent_io\slots\<slot>.txt` (one line per body: `x,y,z,rotation`). Slots on disk survive game restarts. | Never. |
| `reset,<slot>[,<dx>,<dy>]` | Teleports the whole player to `<slot>`, shifted by `(dx, dy)` world units (the agent uses this for small start jitter), and zeroes all velocities. Loads the slot from disk if it isn't in memory. | The slot doesn't exist in memory or on disk, or the slot file has a different number of bodies than the player. |
| `resetat,<x>,<y>[,<dx>,<dy>]` | Puts the pot at `(x+dx, y+dy)` with the whole player in the **template pose**, rotated upright, all velocities zeroed. If the pot overlaps terrain, moves the whole player up in `PotClearStep` steps until it is clear. The template is slot `_template` (`python -m agent.sections save-template`). If there is none, the current pose is captured as the template the first time. | The pot still overlaps terrain after 40 nudges (4 units with the default step). |
| `timescale,<x>` | Sets `Time.timeScale` (clamped to 0 to 100). **Experimental:** check physics still behaves before trusting it. If the game is paused, it takes effect on resume. | `<x>` isn't a number. |

Any other command is rejected and logged as `Unknown command: ...`.

## 4. Windows setup

**Run every command from the repo folder** (the folder with `mod.cs`, `sections.json` and
`agent\`). Paths like `sections.json` and `runs\` are relative to it.

The examples use cmd. PowerShell differences are noted where they matter.

### 4.1 Build and install the mod

Needs the .NET SDK and BepInEx already installed in the game. `CS-530.csproj` references the
DLLs that sit next to it, so no path edits are needed.

```bat
cd C:\path\to\gettingOverItAI
dotnet build -c Release
copy bin\Release\net472\TimerCheckpointMod.dll "<game folder>\BepInEx\plugins\"
```

Start the game once. Check the BepInEx log for `Agent I/O folder: ...` and the body list, and
check that the control strip shows in the top-left corner. Then check the pot index (section 2).

### 4.2 Python environment (once)

```bat
cd C:\path\to\gettingOverItAI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q
```

In PowerShell, activate with `.venv\Scripts\Activate.ps1` (see
[troubleshooting](#9-troubleshooting) if it is blocked). The tests need no game.

Every new terminal: `cd` to the repo folder and activate `.venv` again.

### 4.3 Point Python at the mod's I/O folder

All agent commands read the I/O folder from the `GOI_IO_DIR` environment variable, so set it
once per terminal and you can leave `--io-dir` off every command:

```bat
:: cmd (no quotes around the value, even with spaces)
set GOI_IO_DIR=C:\Program Files (x86)\Steam\steamapps\common\Getting Over It\agent_io
```

```powershell
# PowerShell
$env:GOI_IO_DIR = "C:\Program Files (x86)\Steam\steamapps\common\Getting Over It\agent_io"
```

Use your actual game folder (or the `Directory` you set in the config). To make it permanent
for new terminals: `setx GOI_IO_DIR "C:\...\agent_io"`. Any command also takes
`--io-dir "C:\...\agent_io"`, which wins over the variable. If neither is set, Python uses
`agent_io` inside the current folder, which will not match the mod.

### 4.4 Hammer movement (no calibration needed)

By default the agent moves the hammer **the same way as the original `dLearn.py`**:

- **Actions:** 48 angles × 2 radii, 100 and 800 mouse counts, so 96 actions.
- **One move per action:** at the start of each action it sends one relative mouse move, from
  the last offset it commanded to the new one, exactly as `move_mouse_to_action` does. Then it
  leaves the mouse alone for 0.16 s.
- **Full extension:** 800 is past the game's cap, so the 800 actions always extend the hammer
  fully.
- **No setup:** nothing to calibrate.

`python -m agent.actions` prints the action table.

**96 actions learn more slowly than 16.** DQN has to try and compare every action in every
kind of situation, so 6 times more actions needs roughly that many more samples before it
settles. On the mock, 96 actions took about 10,700 steps to reach 80% success, against about 8,600 for 16
actions, and both reached 100% by 30,000 steps. The mock is easy, so the gap in the real game
is likely bigger. For a faster
first run, use 8 angles (16 actions) with `--num-angles 8`, or change `num_angles` in
`agent/config.py`. A trained model only works with the action set it was trained on.

| Option | What it does |
|---|---|
| `--num-angles N` | Number of directions (default 48). Actions = N × 2. |
| `--resync` | Fixes offset drift, which the original `dLearn.py` has too. After an 800 move the agent *thinks* the offset is 800, but the game stopped the cursor at its cap, so the next move starts from the wrong place. With `--resync`, each action first reads where the game's hammer target actually is and corrects the tracked offset. Off by default, to match `dLearn.py` exactly. |
| `--action-mode closed_loop` | Steers the hammer target toward fixed points every frame. It needs `--calibrate` (below), and in the real game it didn't extend the hammer fully. |

**Calibration (closed_loop mode only).** Stand the pot on flat ground, run
`timeout /t 5 && python -m agent.actions --calibrate`, click into the game, and copy the printed
`pixels_per_unit` and `hammer_reach` into `agent/config.py`.

### 4.5 Applying a patch (and your git identity)

```bat
git am --keep-cr dqn-agent.patch
```

`git am` records you as the **committer** of every commit it creates, using your local git
identity (the patch's own author is just `Claude <noreply@anthropic.com>`). Before applying or
pushing to a public repository, set a name and email that don't identify you, for example your
GitHub noreply address (GitHub, Settings, Emails, "Keep my email addresses private"):

```bat
git config user.name "your-github-username"
git config user.email "<id>+<username>@users.noreply.github.com"
```

Check with `git log --format="%an <%ae> | %cn <%ce>" -3` after applying. Commits already
pushed keep the identity they were made with, and so does the history of the existing repository.

## 5. Recording sections

A section is one stretch from a checkpoint to the next, and gets its own model.
`sections.json` already has two, from the checkpoints we picked:

| Section | Start | Goal |
|---|---|---|
| `s01` | (-44.3, -2.4) | (-0.7, 5.9) |
| `s02` | (-0.7, 5.9) | (24.2, 47.2) |

Neither has waypoints yet. The goal is a circle (radius 1.0). Touching it is a success, at any
speed: the pot doesn't have to stop. If you want it to, add `"max_speed": 0.5` to a section's
`goal` in `sections.json`.

### Section starts: nothing to record

Each episode teleports the pot to the section's `start_pos` from `sections.json` with
`resetat` (template pose, upright, nudged clear of terrain, plus the small start jitter). It
then waits until the pot is at rest (speed at most 0.2, for up to 3 s), so each episode starts calm. So training works
straight from the coordinates. Nothing needs to be saved in the game first.

**Optional, once:** save a good template pose. Stand the pot upright on flat ground with the
hammer resting normally, then run:

```bat
python -m agent.sections save-template
```

Without this, the mod uses whatever pose the player is in at the first `resetat`.

**Optional override:** if a start needs an exact pose that `resetat` can't reproduce (for
example the pot leaning on a ledge), put the pot there, let it come to rest, and run:

```bat
python -m agent.sections save-start --name s01
```

This sends `save,s01` (written to `agent_io\slots\s01.txt`), updates `start_pos` in
`sections.json` to the live pot position, and prints the pot speed, which should be about 0.
From then on, resets for `s01` use that snapshot. To go back to `resetat`, delete `slots\s01.txt`.
Training prints `[agent] no saved start 's01', using resetat (...)` once when there is no snapshot.

`save-start` only works for a name that is already in `sections.json`. To add a new section,
add an entry by hand (copy the `s02` block) or use `record` below.

### Add waypoints where the route bends (and where it goes left)

Progress is measured along the route: start, then the waypoints, then the goal. With no
waypoints the route is a straight line. **s01 runs from (-44.3, -2.4) to (-0.7, 5.9), so its
straight line points right and slightly up.** Moving left then scores as giving progress back
(negative reward), and behind the start it scores 0. If the map really makes you go left, or
around a tree, put a waypoint there. Moving toward the waypoint is then progress, and the
agent is rewarded for following the real path. `s02` (a 41-unit climb) needs waypoints at its
bends too.

```bat
:: put the pot at the bend (fly with F3), then:
python -m agent.sections add-waypoint --name s01
:: or type coordinates:
python -m agent.sections add-waypoint --name s01 --at -50.0 1.0
:: see the numbered list, with each waypoint's distance along the route:
python -m agent.sections show
:: remove one by its number, or all of them:
python -m agent.sections remove-waypoint --name s01 --number 2
python -m agent.sections remove-waypoint --name s01 --all
```

Each new waypoint is **inserted where it fits along the route** (wherever it makes the route
shortest), so you can add them in any order. It prints the updated list. For a route that
doubles back on itself, auto-placement can guess wrong: record those in route order with
`--append`, which always puts the new point last (just before the goal). The coordinates are
the pot's position, the same numbers as `potX, potY` in `state.txt`.

### Other section commands

```bat
python -m agent.sections show                      :: list sections, numbered waypoints, route length
python -m agent.sections record --name s03         :: interactive: start, waypoints, goal in one go
```

`record` asks you to put the pot at the start and press Enter, then press Enter at each
waypoint and `g` at the goal (`q` quits without saving). It takes `--goal-radius` (default 1.0)
and `--max-speed` (default 0.5). All section commands take `--file` to use another JSON file.

## 6. Training

Have the game running with the mod, the pot anywhere (each episode teleports to the
section's start). From the repo folder with `.venv` active and `GOI_IO_DIR` set:

```bat
python -m agent.train --env game --sections sections.json --section s01
```

After pressing Enter, **click into the game window** and leave the mouse alone. Until you do,
the game is auto-paused and training waits. It prints **one line per episode**, with its number and
how it ended:

```
ep    41 | Success  |   87 steps | reward 1062.30 | best progress  20.15 | epsilon 0.93 | loss 38.20
ep    42 | Died     |   12 steps | reward -1004.10 | best progress   0.40 | epsilon 0.93 | loss 41.75
ep    43 | Step cap | 1000 steps | reward  -22.67 | best progress  19.96 | epsilon 0.93 | loss 40.10
```

What each part means:

| Part | Meaning |
|---|---|
| `ep 41` | Episode number (counting from 0, and carrying on after `--resume`). |
| `Success` / `Died` / `Step cap` | How it ended: reached the goal, touched the water, or ran out of steps (`Stalled` only with `--stall-steps`). |
| `87 steps` | Macro-actions in the episode (each holds the mouse for 0.16 s of game time). |
| `reward` | The total reward the agent collected in the episode (the sum of its per-step rewards, including the success bonus and death penalty). Higher is better. |
| `best progress` | The furthest the pot got along the route, in world units measured from the first point. The route's full length is in `episodes.csv`. |
| `epsilon` | The chance the agent picks a random action to explore. It starts at 1.00 and falls to 0.05 over the first 20,000 steps. |
| `loss` | The mean training loss (Huber) over the episode's updates; `-` before learning starts. Values in the hundreds are normal while the success and death rewards are 1000. |

Every few episodes (`--print-every`, default 10) it also prints the curriculum stage and, on the
real game, how close the cursor got to a screen edge.

**Run length:** a session is **200 episodes** by default. `--episodes N` changes that (a resumed
run adds N more). `--steps N` is an optional extra cap in macro-actions; with both, it stops at
whichever comes first.

When the run ends (or you press Ctrl+C) it prints the totals once:

```
Run finished: 200 episodes this run
  Success: 3 (first at episode 41)
  Died: 28 (first at episode 5)
  Step cap: 169 (first at episode 0)
```

### Charts while training is still running

```bat
python -m agent.plot_learning runs\path
```

It starts with `Read N episodes from <path>` so you can see which file it used.

This reads `episodes.csv` (written after every episode, so it works on a run that is still going,
was stopped with Ctrl+C or crashed) and writes `runs\path\learning_curves.png`: the share
of recent episodes that succeed, die or hit the step cap, best progress, return, and the training loss (dots per episode plus a rolling average), with green
lines where the curriculum stage advanced. The Q-values (the mean over each episode's steps of the largest Q-value and of the chosen action's Q-value) get their own panel and `q_curve.png`. The loss is also written on its own as `loss_curve.png`
(skipped until some episode has a loss, because learning starts after the first 1,000 steps). It
also prints a text summary with the first
success/death/step cap. `--window 30` changes the smoothing and `--show` opens a window. It needs
`pip install matplotlib` (included in `requirements.txt`). A half-written last row is skipped, and a
run with just one episode still plots.

### When an episode ends

| Ends when | Kind | Notes |
|---|---|---|
| The pot reaches the goal circle (any speed, unless the goal has a `max_speed`) | success (terminal, the potential ends at the goal's) | `success_bonus` (1000). |
| The player dies (touches the water by the start) | death (terminal) | `death_penalty` (1000), plus the potential you had built up (the episode ends at the lowest potential, and no new-best bonus is paid on that step). Dying never beats staying alive. The next reset waits for the game's own respawn (~1 s, plus 1 s), then teleports to the section start. |
| `--max-steps` macro-actions (default 1000, about 3 minutes of game time) | time limit (truncated) | The learner still bootstraps from the last state. |
| `--stall-steps N` steps with no new best progress (**off by default**) | stall (truncated) | Opt-in, e.g. `--stall-steps 300` (about 50 s), to save time when the pot is stuck. |

**Falls, drops and going left never end an episode.** Climbing over an obstacle and dropping
down its far side is progress along the route, and the reward treats it that way. Falling back
down the route loses the progress reward that had been earned. That is the "fall penalty",
and it's built in. There is also an extra `--fall-penalty X` (default 0, off). It applies only
to a big drop (3+ units) that lands with no forward progress along the route.

Optional extra "death" checks, off by default (set in `agent/config.py` or per section in
`sections.json`): `death_below_start` (falling this far below the start height counts as death)
and `death_behind_start` (getting this far behind the start counts as death). `--no-death`
turns those checks off for a run. It doesn't affect the real water death.

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--episodes N` | 200 | Episodes to train in this run (added on top when resuming). |
| `--steps N` | off | Optional cap on macro-actions in this run; the run stops at whichever limit comes first. |
| `--max-steps N` | 1000 | Episode length cap (truncation). |
| `--stall-steps N` | off | Opt in: end the episode (truncation) after N steps with no new best progress. |
| `--death-penalty X` | 10 | Penalty for a real death (the water). |
| `--fall-penalty X` | 0 | Extra penalty for a big drop with no forward route progress. Off by default. |
| `--num-angles N` | 48 | Hammer directions; actions = N × 2. `8` gives 16 actions and learns faster. |
| `--resync` | off | Correct the mouse offset drift (see 4.4). |
| `--action-mode closed_loop` | `offset` | The older steering mode (needs calibration). |
| `--obs-mode full` | `basic` | 11 inputs (adds contact flags and hammer target) instead of 7. |
| `--time-scale X` | off | Sends `timescale,X` at startup. Experimental. |
| `--run-dir DIR` | `runs\<section>` | Where checkpoints and logs go. |
| `--checkpoint-every N` | 2000 | Save `latest.pt` every N steps. |
| `--print-every N` | 10 | Print every N episodes. |
| `--no-transitions` | | Don't write `transitions.csv`. |
| `--no-save-buffer` | | Don't save or load the replay buffer. |
| `--seed N` | 0 | Random seed. |
| `--lr`, `--eps-decay-steps`, `--learning-starts`, `--no-double` | | DQN knobs for sweeps. |

Without `--section`, it trains the old height-only task: the first reset saves wherever the
player is standing as slot `default` and every episode restarts there.

### Curriculum: one model for the whole route

With a list of ordered checkpoint points you can train **one model** for the whole route instead
of one per section, and start episodes from the points in a schedule. Put the points in a
file called **`path.txt`** in the repo folder, one point per line, in route order, start first
and final goal last. Each point is a pose where the pot is at rest. Paste them as you were
given them; the reader is lenient:

```
-44.3, -2.4
-40.1, -1.8
...
24.2, 47.2
```

It accepts `x, y`, `x y`, `x;y`, tab separated, `(x, y)`, `[x, y]`, `x=1.5 y=2`, numbered lines
(`12: x, y`), trailing commas, blank lines, `#` or `//` comments, one header line such as
`x, y` at the top, and a whole JSON list. A line it can't read stops training with a message
naming the line, for example `path.txt line 7: expected two numbers (x and y) but found 3`.
A point repeated from the line before is dropped. `path.sample.txt` is a sample with only the
three checkpoints we have (it is not the real route): do not train on it. `points.json`
(see `points.example.json`) is also accepted, for options like `goal_radius`: `--points points.json`.

```bat
python -m agent.train --env game --io-dir "<game folder>\agent_io"
```

With `path.txt` in the folder you run from, that is all: a run with no `--section` on the real
game uses it (`--points other.txt` uses another file, and `--section s01` still trains one
section). It prints `Read 50 points: (-44.30, -2.40), ..., (24.20, 47.20) from path.txt`, so check that
count and the first and last points before you let it run.

The run goes to `runs\path\` (named after the points file; `--section s01` uses `runs\s01\`, and `--run-dir` overrides either). The points are the route's waypoints, so progress is measured
along the whole route from point 0 and the reward is the fixed one (Phi = k * progress, death
penalty, success bonus). Every episode starts with `resetat` at one of the points (with the usual
start jitter), so no recording is needed. The route bends where your points bend: put a point
wherever the climbable path turns, like waypoints.

**Default behaviour:** every episode starts at point 0 and aims for the final point. The other
points only guide the reward (progress along the route), so there is nothing to advance and no
stage to track. The run is 200 episodes unless you say otherwise.

**Optional forward curriculum (`--curriculum forward`):** stage 1 uses the first 5 points with the
goal 5 points ahead, and each stage moves the goal 5 points further until it is the final point.
It advances when at least 70% of the last 20 newest-stage episodes succeeded
(`--stage-size 5`, `--advance-threshold 0.7`, `--advance-window 20`), and `--mix 0.2` starts 20%
of episodes from earlier stages to limit forgetting. It goes to `runs\path_forward\`, prints
`start N, goal M` on each episode line, and every `--print-every` episodes a stage line such as
`stage 3/10 (forward): ...`. The stage is saved in `latest.pt`, so `--resume` continues at the same
stage (it refuses a different points file, mode or `--stage-size`). The reverse curriculum
(starting near the end) was removed.

`episodes.csv` has the columns `stage`, `n_stages`, `start_index`, `goal_index`, `from_frontier`,
`stage_success_rate` and `advanced` (in the default run: stage 1 of 1, start 0, goal the last
point); `best_progress` is measured from point 0 and `route_length` is the whole route.
Evaluation (`--eval N --points path.txt --resume`) always runs from point 0 to the final goal.

**Goal radius and speed:** reaching the goal point is a success even while the pot is moving.
`--goal-radius 2.0` sets how close counts (default 2.0), and `--goal-max-speed 0.5` optionally
also requires a slow pot (default: no speed check). `path.txt` has no place for these, so use the
flags (or `points.json`).

Try it without the game: `python -m agent.train --env mock --points mock --stage-size 3` (the mock
has its own points and never picks up `path.txt`).

### Mouse and the screen edge

The agent moves the real mouse with relative deltas of up to 800 counts, and the game's cursor
is unlocked, so the OS stops it at the screen edge. 800 counts is more than half the height of
a 1080p screen (540), so a big vertical move from the middle already reaches the edge, and
small errors (pointer acceleration, the hammer's reach cap) pile up. Whether this costs
anything depends on whether the game follows the cursor position or raw mouse deltas, which
the game's code doesn't settle, so there are two diagnostics and two fixes.

- **Check it now:** watch the cursor during training. If it sits against a screen edge, the
  moves toward that edge are being lost. The mod also logs every 30 s, for example
  `Cursor near a screen edge in 412 of 1800 frames (22.9%), now at (1919, 311) of 1920x1080`,
  and Python prints `cursor near a screen edge before 60/200 moves (30%), recentered 12x` with
  each progress line. A high percentage means the edge is a problem.
- **Python recentering** (`--recenter-cursor`, real game only): `episode` (default) puts the cursor
  back at the window center once per episode, while the pot settles; `edge` also does it before
  any move that would run into an edge; `off` never touches it (the old behaviour). A recenter
  is a cursor jump, so if the game follows the cursor position you can see one stray hammer
  motion, which is why `episode` only does it at resets.
- **Mod locking** (`LockCursor = true` in the cfg, needs a mod rebuild): Unity then holds the
  cursor at the window center and hides it, so no edge exists at all. It unlocks for the Escape
  menu, F8 and focus loss. Try it if the percentage stays high. Leave it off if hammer control
  feels wrong with it on.

If you still see an edge problem, the cheap fix is smaller `pixel_radii` (for example 100 and
400), which also means retraining.

### Pause, stop, resume

- **Pause:** press **F8** or **Escape** in the game, or switch to another window. The game
  freezes, the banner shows, Python prints `[agent] paused (<reason>), sending no input` and
  waits as long as needed. F8 again (Escape again, or click back into the game and wait 1 s)
  resumes the same episode.
- **Stop:** press **Ctrl+C once** in the training terminal. It prints
  `Interrupted, saving checkpoint (don't press Ctrl+C again)...`, saves `latest.pt` and
  `latest_buffer.npz`, and exits with `Saved runs\s01\latest.pt at step ... Resume with ...`.
  The unfinished episode is dropped, but its transitions are already in the buffer. Saves go
  to a temp file and are then renamed, so even an interrupted save keeps the previous
  checkpoint. A checkpoint is also saved every 2,000 steps, so a crash loses at most that.
- **Resume:**

```bat
python -m agent.train --env game --sections sections.json --section s01 --resume
```

`--resume` with no value loads `runs\<section>\latest.pt` and its buffer; `--resume path\to\x.pt`
loads a specific file. It restores the networks, optimizer, step count (so epsilon carries on),
episode counter, replay buffer and random state, and prints
`Resumed from ... at step ... (episode ..., epsilon ..., buffer ...)`. `--steps N` trains N
more steps, and the CSV logs keep appending.

**Starting fresh never mixes with an old run.** Without `--resume`, training builds a new network
and, if the run folder already holds an earlier run (`episodes.csv`, `latest.pt` and so on), first
moves that folder to `<run folder>_old_<date-time>` (for example `runs\path_old_20261123-101500`)
and says so. The new run's `episodes.csv` and `plot_learning` start from episode 0. To keep going
with the old policy, use `--resume` instead.

### Try it without the game (any OS)

```bat
python -m agent.train --env mock --section ledge1 --episodes 200
```

The mock has built-in sections `ledge1` to `ledge6` and does not need `--sections`. It is a toy
world for testing the pipeline, not the game's physics.

## 7. Evaluating and the random baseline

Evaluation runs greedy episodes (epsilon 0) with no training. It loads the saved model from the run
folder automatically (`runs\path\latest.pt`, or the folder from `--section` / `--run-dir`) and
writes `eval_dqn.csv` there (one row per episode, then the success rate and mean best progress). As with
training, click into the game window after pressing Enter.

```bat
:: trained model (latest checkpoint of s01)
python -m agent.train --env game --sections sections.json --section s01 --eval 20

:: the route model in runs\path
python -m agent.train --env game --io-dir "<game folder>\agent_io" --eval 20

:: random baseline on the same section (no model needed)
python -m agent.train --env game --sections sections.json --section s01 --eval 20 --policy random
```

Each episode prints `eval ep N: success ..., died ..., steps ..., best progress ..., height gained ..., return ...`,
then a JSON summary with `success_rate`, `death_rate`, `mean_steps`, `mean_best_progress`, `route_length`,
`mean_height_gain` and `mean_return`. The random baseline writes `eval_random.csv`.
Use the same `--eval N` and `--seed` for both so the comparison is fair.

On the mock, training also keeps `best.pt` (the best greedy policy so far), so you can use
`--resume runs\ledge1\best.pt` there. On the real game only `latest.pt` is written.

## 8. Where results are saved

| Path (from the repo folder) | What |
|---|---|
| `runs\<section>\config.json` | All settings and arguments for the run (rewritten at each start). |
| `runs\<section>\latest.pt` | Latest checkpoint: networks, optimizer, step and episode counters, random state. |
| `runs\<section>\latest_buffer.npz` | Replay buffer saved with it. |
| `runs\<section>\episodes.csv` | One row per episode: `episode, env_steps, length, return, success, died, falls, stalled, best_progress, route_length, best_height, start_height, epsilon, mean_loss, wall_s`, and with `--points` also `stage, n_stages, start_index, goal_index, from_frontier, stage_success_rate, advanced`. Use it for learning curves. |
| `runs\<section>\learning_curves.png` | Written by `python -m agent.plot_learning` (see section 6). |
| `runs\<section>\transitions.csv` | One row per macro-action: raw mod frame before and after, action, reward, terminated, truncated, frames held. For a later dynamics model. |
| `runs\<section>\best.pt` | Mock only. |
| `<I/O folder>\slots\<slot>.txt` | Saved section starts (`s01.txt`, `s02.txt`, ...), one line per body. |
| `<I/O folder>\state.txt`, `command.txt` | The live protocol files. |
| `sections.json` | Section starts, waypoints and goals. |

`runs\` and `agent_io\` are in `.gitignore`. Back up a run by copying its whole folder.

## 9. Troubleshooting

**The agent doesn't move the hammer / training seems stuck.**
Python only moves the mouse while the window titled "Getting Over It" is in front, and the mod
auto-pauses when it isn't. Click into the game and wait 1 second. If the red banner says
`F8 to resume`, press F8. Don't touch the mouse while it trains.

**Sleep, screen lock and screensaver.**
A locked screen or a screensaver takes focus from the game, so training pauses and waits (it
does not crash). After you unlock, click into the game. Sleep stops everything until the PC
wakes. For long runs, plug in and turn off sleep and the screensaver (for example
`powercfg /change standby-timeout-ac 0`), or press Ctrl+C before leaving and `--resume` later.

**PowerShell: "running scripts is disabled on this system" when activating `.venv`.**
Allow it for this window only: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`,
then `.venv\Scripts\Activate.ps1`. Or allow it for your user once:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`. Or use cmd and
`.venv\Scripts\activate.bat`.

**`CommandRejected: Mod rejected 'resetat,...' ... couldn't place the pot clear of terrain`.**
The start coordinates in `sections.json` are inside terrain by more than 4 units, or far from
where you meant them to be. Check `start_pos`, or fly there and run `save-start` for an exact snapshot.

**`CommandRejected: Mod rejected '...'`** for any other command (`lastCmdOk = 0`). Check the
BepInEx log for the reason:
- `Slot file ... has N bodies, player has M`: a slot (or `_template`) was saved with a
  different player setup. Delete it from `slots\` or save it again.
- `Unknown command: ...`: Python and the mod are out of step. Rebuild and reinstall the mod.

A missing section slot (`reset: no slot 's01' ...` in the log) is **not** an error any more:
training falls back to `resetat` automatically.

**`TimeoutError: No new frame in ...\state.txt for 2.0s`.**
The game isn't running with the mod, the I/O folder doesn't match (compare `GOI_IO_DIR` with
`Agent I/O folder:` in the log), or the mod is an old build (its lines aren't `v5`, so Python
ignores them). For `save-start`, `add-waypoint` and `record`, it can also mean the game stops
updating while its window is in the background; in that case run the command with a delay
and click into the game, for example `timeout /t 5 && python -m agent.sections save-start --name s01`.

**`TimeoutError: Mod did not acknowledge '...'. Is this the updated mod.cs?`**
`state.txt` is updating but the mod never ran the command: usually an old DLL in
`BepInEx\plugins`. Rebuild and copy the DLL again, and make sure there is only one copy.

**`KeyError: No section 's03' in sections.json`** or `StopIteration` from `save-start` /
`add-waypoint`: the name isn't in `sections.json`. Check `python -m agent.sections show`, add
the section, and check you are in the repo folder.

**Pot position looks wrong (doesn't follow the cauldron).**
Wrong `PotBody` / `PotSpinBody`. See section 2.

## 10. Cheat sheet

```bat
:: every new terminal
cd C:\path\to\gettingOverItAI
.venv\Scripts\activate
set GOI_IO_DIR=C:\...\Getting Over It\agent_io

:: once
python -m agent.sections save-template                        :: optional: pot upright on flat ground
python -m agent.sections add-waypoint --name s01              :: at each bend / leftward detour
python -m agent.sections show                                 :: check the numbered waypoint list
python -m agent.sections save-start --name s01                :: optional: exact start snapshot

:: train / resume / evaluate
python -m agent.train --env game --sections sections.json --section s01
python -m agent.train --env game --sections sections.json --section s01 --resume
python -m agent.train --env game --sections sections.json --section s01 --eval 20 --resume
python -m agent.train --env game --sections sections.json --section s01 --eval 20 --policy random
```

| In game | |
|---|---|
| F3 | Fly on/off (WASD/arrows, Left Shift = fast) |
| F5 / F6 | Save / load one in-memory position |
| F7 | Log the body list |
| F8 | Pause / resume the agent |
| Escape | Game menu; the agent waits while it is open |
| Ctrl+C (terminal, once) | Save and stop training |
