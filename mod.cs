using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using UnityEngine;
using BepInEx;
using BepInEx.Configuration;

[BepInPlugin("com.yourname.goi.timercheckpoint", "GOI Timer & Checkpoints", "1.0.0")]
public class TimerCheckpointMod : BaseUnityPlugin
{
    private GUIStyle timerStyle;

    // Player & Camera references
    private PlayerControl playerControl;
    private GameObject playerRoot;
    private Rigidbody2D[] playerBodies;
    private Camera gameCamera;

    // Checkpoint variables
    private Vector3[] savedPositions;
    private float[] savedRotations;
    private bool hasCheckpoint = false;

    // ---- Agent I/O (see agent/README.md for the line format) ----
    // Bump this if the state line format changes; Python checks it.
    private const string STATE_VERSION = "v5";
    private ConfigEntry<string> ioDirConfig;
    private ConfigEntry<int> potBodyIndexConfig;
    private ConfigEntry<int> potSpinBodyIndexConfig;
    private ConfigEntry<float> potClearRadiusConfig;
    private Rigidbody2D potBody;
    private Rigidbody2D spinBody;
    private int potIdxResolved = -1;
    private int spinIdxResolved = -1;
    private const string TEMPLATE_SLOT = "_template";
    private string stateFilePath;
    private string commandFilePath;
    private DateTime lastCommandWrite = DateTime.MinValue;
    private long lastCommandSeq = 0;
    private int lastCommandOk = 1; // 1 = last command worked, 0 = failed (e.g. unknown slot)
    private string slotDir;
    private Collider2D hammerCollider;
    private PlayerSounds playerSounds;
    private readonly ContactPoint2D[] contactBuffer = new ContactPoint2D[16];
    private readonly Dictionary<string, Vector3[]> slotPositions = new Dictionary<string, Vector3[]>();
    private readonly Dictionary<string, float[]> slotRotations = new Dictionary<string, float[]>();
    private float lastWriteWarning = -10f;

    // Pause: F8 toggles it; losing window focus pauses too (resumes 1 s after focus comes back).
    // Paused = Time.timeScale 0, so the episode is frozen mid-step and nothing is lost.
    private ConfigEntry<bool> autoPauseConfig;
    private ConfigEntry<bool> menuPauseConfig;
    private ConfigEntry<bool> lockCursorConfig;
    private ConfigEntry<float> edgeMarginConfig;

    // Cursor edge diagnostics: with the cursor unlocked the OS stops it at the screen edge, and if the
    // game derives its mouse delta from the cursor, moves in that direction are swallowed.
    private long cursorSamples = 0;
    private long cursorNearEdge = 0;
    private float nextEdgeLog = 0f;
    private bool userPaused = false;
    private bool focusPaused = false;
    private float focusRegainedAt = -1f;
    private bool pauseApplied = false;
    private float desiredTimeScale = 1f;
    private GUIStyle pauseStyle;

    // The game's Escape menu (SettingsManager.ToggleMenu) pauses only through Time.timeScale = 0.
    // While it is open the mod keeps timeScale at 0 and reports paused = 3.
    private SettingsManager settingsManager;
    private FieldInfo menuField;
    private float nextMenuScan = 0f;
    private bool menuWasOpen = false;
    private float lastMenuWarning = -10f;

    // Real deaths: the water at the start has a RestartOnContact script. When the player touches it,
    // the game sets RestartOnContact.resetting = true, fades out, and 1 s later calls
    // Saviour.ResetPlayerButNotDialogue, which puts the player back at the game start.
    private RestartOnContact[] deathZones;
    private FieldInfo resettingField;
    private float nextDeathZoneScan = 0f;
    private bool wasDying = false;
    private int deathCount = 0;

    // Fly hack variables
    private bool isFlying = false;
    private float flySpeed = 15f;
    private float boostMultiplier = 3f;

    void Awake()
    {
        ioDirConfig = Config.Bind("AgentIO", "Directory",
            Path.Combine(Paths.GameRootPath, "agent_io"),
            "Folder for state.txt (mod -> Python) and command.txt (Python -> mod). Point the Python agent at the same folder with --io-dir.");
        potBodyIndexConfig = Config.Bind("AgentIO", "PotBody", -1,
            "Index into the player's Rigidbody2D list (F7 prints it) for pot position/velocity. -1 = auto: the body the game's own PotSounds script uses (falls back to 1).");
        potSpinBodyIndexConfig = Config.Bind("AgentIO", "PotSpinBody", -1,
            "Index of the body used for pot angular velocity. -1 = the pot body itself (the game's PotSounds reads its spin from that same body).");
        potClearRadiusConfig = Config.Bind("AgentIO", "PotClearStep", 0.1f,
            "resetat: if the pot overlaps terrain, move the whole player up by this many world units and try again (up to 40 times).");
        menuPauseConfig = Config.Bind("AgentIO", "MenuPause", true,
            "Treat the game's Escape menu (in the game scene only) as an agent pause: keep Time.timeScale at 0 while it is open and report paused = 3.");
        lockCursorConfig = Config.Bind("AgentIO", "LockCursor", false,
            "Experimental. Lock the cursor (hidden, held at the window center, no screen edge) while the agent runs. It is unlocked and shown while the game menu is open, while paused, and when the window is not focused. false = the original behaviour: always unlocked and visible.");
        edgeMarginConfig = Config.Bind("AgentIO", "EdgeMarginFraction", 0.05f,
            "Diagnostics: the cursor counts as 'near an edge' within this fraction of the screen size. The share of such frames is logged every 30 s.");
        autoPauseConfig = Config.Bind("AgentIO", "AutoPauseOnFocusLoss", true,
            "Freeze the game when its window loses focus, and resume 1 s after it regains focus. F8 pauses manually.");

        Directory.CreateDirectory(ioDirConfig.Value);
        stateFilePath = Path.Combine(ioDirConfig.Value, "state.txt");
        commandFilePath = Path.Combine(ioDirConfig.Value, "command.txt");
        slotDir = Path.Combine(ioDirConfig.Value, "slots");
        Directory.CreateDirectory(slotDir);
        Logger.LogInfo("Agent I/O folder: " + ioDirConfig.Value);
    }

    void Start()
    {
        timerStyle = new GUIStyle();
        timerStyle.fontSize = 16;
        timerStyle.normal.textColor = Color.yellow;
    }

    void Update()
    {
        if (playerRoot == null)
        {
            playerControl = FindObjectOfType<PlayerControl>();
            if (playerControl != null)
            {
                playerRoot = playerControl.gameObject;
                playerBodies = playerRoot.GetComponentsInChildren<Rigidbody2D>();
                EnableTrackpadMode(playerControl);
                hammerCollider = GetPrivateField<Collider2D>(playerControl, "hammerCollider");
                playerSounds = FindObjectOfType<PlayerSounds>();
                ResolvePotBody();
                LogBodies();
            }
        }

        UpdateCursor();

        if (gameCamera == null && playerBodies != null && playerBodies.Length > 0)
        {
            gameCamera = FindGameplayCamera(playerBodies[0].position);
        }

        // Hotkey: F8 to pause/resume the agent (freezes the game)
        if (UnityEngine.Input.GetKeyDown(KeyCode.F8))
        {
            userPaused = !userPaused;
            Logger.LogInfo("Agent " + (userPaused ? "paused" : "resumed"));
        }
        UpdatePause();
        UpdateDeaths();

        ProcessCommands();
        WritePythonData();

        // Hotkey: F7 to print the Rigidbody2D list (to check which index is the pot)
        if (UnityEngine.Input.GetKeyDown(KeyCode.F7) && playerBodies != null)
        {
            LogBodies();
        }

        // Hotkey: F3 to Toggle Fly Hack
        if (UnityEngine.Input.GetKeyDown(KeyCode.F3) && playerBodies != null)
        {
            ToggleFly();
        }

        // Execute Fly Movement if active
        if (isFlying && playerBodies != null)
        {
            HandleFlyMovement();
        }

        // Hotkey: F5 to Save Checkpoint
        if (UnityEngine.Input.GetKeyDown(KeyCode.F5) && playerBodies != null)
        {
            SaveCheckpoint();
        }

        // Hotkey: F6 to Load Checkpoint
        if (UnityEngine.Input.GetKeyDown(KeyCode.F6) && hasCheckpoint && playerBodies != null)
        {
            LoadCheckpoint();
        }
    }

    private void EnableTrackpadMode(PlayerControl pc)
    {
        // Set trackpad = true via reflection (works regardless of public/private field visibility)
        FieldInfo trackpadField = typeof(PlayerControl).GetField(
            "trackpad",
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance
        );
        if (trackpadField != null)
        {
            trackpadField.SetValue(pc, true);
        }
        PlayerPrefs.SetInt("Trackpad", 1);
    }

    private Camera FindGameplayCamera(Vector3 potWorldPos)
    {
        // 1. Try grabbing the camera from GOI's CameraControl script first
        var camCtrl = FindObjectOfType<CameraControl>();
        if (camCtrl != null)
        {
            Camera c = camCtrl.GetComponent<Camera>();
            if (c != null) return c;
            c = camCtrl.GetComponentInChildren<Camera>();
            if (c != null) return c;
        }

        // 2. Fallback: find the active camera where the pot is actually centered inside the viewport [0..1]
        foreach (Camera c in Camera.allCameras)
        {
            if (!c.isActiveAndEnabled) continue;
            Vector3 vp = c.WorldToViewportPoint(potWorldPos);
            if (vp.z > 0 && vp.x >= 0.05f && vp.x <= 0.95f && vp.y >= 0.05f && vp.y <= 0.95f)
            {
                return c;
            }
        }

        return Camera.main;
    }

    private void ToggleFly()
    {
        isFlying = !isFlying;

        for (int i = 0; i < playerBodies.Length; i++)
        {
            playerBodies[i].velocity = Vector2.zero;
            playerBodies[i].angularVelocity = 0f;
            playerBodies[i].gravityScale = isFlying ? 0f : 1f;
        }

        Logger.LogInfo("Fly Mode: " + (isFlying ? "ON" : "OFF"));
    }

    private void HandleFlyMovement()
    {
        Vector3 moveDir = Vector3.zero;

        if (UnityEngine.Input.GetKey(KeyCode.W) || UnityEngine.Input.GetKey(KeyCode.UpArrow))
            moveDir.y += 1f;
        if (UnityEngine.Input.GetKey(KeyCode.S) || UnityEngine.Input.GetKey(KeyCode.DownArrow))
            moveDir.y -= 1f;
        if (UnityEngine.Input.GetKey(KeyCode.D) || UnityEngine.Input.GetKey(KeyCode.RightArrow))
            moveDir.x += 1f;
        if (UnityEngine.Input.GetKey(KeyCode.A) || UnityEngine.Input.GetKey(KeyCode.LeftArrow))
            moveDir.x -= 1f;

        if (moveDir != Vector3.zero)
        {
            float currentSpeed = flySpeed;
            if (UnityEngine.Input.GetKey(KeyCode.LeftShift))
            {
                currentSpeed *= boostMultiplier;
            }

            Vector3 delta = moveDir.normalized * currentSpeed * Time.deltaTime;

            for (int i = 0; i < playerBodies.Length; i++)
            {
                playerBodies[i].transform.position += delta;
                playerBodies[i].position += (Vector2)delta;
            }
        }
    }

    private void SaveCheckpoint()
    {
        savedPositions = new Vector3[playerBodies.Length];
        savedRotations = new float[playerBodies.Length];

        for (int i = 0; i < playerBodies.Length; i++)
        {
            savedPositions[i] = playerBodies[i].transform.position;
            savedRotations[i] = playerBodies[i].rotation;
        }

        hasCheckpoint = true;
        Logger.LogInfo("Checkpoint saved!");
    }

    private static T GetPrivateField<T>(object obj, string name) where T : class
    {
        FieldInfo f = obj.GetType().GetField(name, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
        return f == null ? null : f.GetValue(obj) as T;
    }

    // Pot body: config index, or (-1) the Rigidbody2D the game's PotSounds script uses for the pot.
    private void ResolvePotBody()
    {
        int n = playerBodies.Length;
        int idx = potBodyIndexConfig.Value;
        if (idx < 0)
        {
            idx = -1;
            PotSounds ps = FindObjectOfType<PotSounds>();
            Rigidbody2D rb = ps != null ? GetPrivateField<Rigidbody2D>(ps, "potRB") : null;
            if (rb != null) idx = Array.IndexOf(playerBodies, rb);
            if (idx < 0)
            {
                idx = Mathf.Min(1, n - 1);
                Logger.LogWarning("Could not find PotSounds.potRB among the player bodies; using body " + idx);
            }
        }
        potIdxResolved = Mathf.Clamp(idx, 0, n - 1);
        int sidx = potSpinBodyIndexConfig.Value;
        spinIdxResolved = sidx < 0 ? potIdxResolved : Mathf.Clamp(sidx, 0, n - 1);
        potBody = playerBodies[potIdxResolved];
        spinBody = playerBodies[spinIdxResolved];
    }

    private void LogBodies()
    {
        for (int i = 0; i < playerBodies.Length; i++)
        {
            Rigidbody2D rb = playerBodies[i];
            Logger.LogInfo($"Body[{i}] name='{rb.name}' mass={rb.mass:F2} pos={rb.position}");
        }
        if (playerControl != null && playerControl.hj != null)
        {
            string a = playerControl.hj.attachedRigidbody != null ? playerControl.hj.attachedRigidbody.name : "null";
            string c = playerControl.hj.connectedBody != null ? playerControl.hj.connectedBody.name : "null";
            Logger.LogInfo($"Shoulder hinge: attached='{a}' connected='{c}'");
        }
        Logger.LogInfo($"Using pot body {potIdxResolved} ('{(potBody != null ? potBody.name : "none")}'), pot spin body {spinIdxResolved}, tip={(playerControl != null && playerControl.tip != null)}, cursor={(playerControl != null && playerControl.fakeCursor != null)}, hammerCollider={(hammerCollider != null)}");
    }

    // True if the hammer collider touches anything that is not part of the player.
    private int HammerContact()
    {
        if (hammerCollider == null || playerRoot == null) return -1;
        int n = hammerCollider.GetContacts(contactBuffer);
        Transform root = playerRoot.transform;
        for (int i = 0; i < n; i++)
        {
            Collider2D a = contactBuffer[i].collider;
            Collider2D b = contactBuffer[i].otherCollider;
            if ((a != null && !a.transform.IsChildOf(root)) || (b != null && !b.transform.IsChildOf(root)))
                return 1;
        }
        return 0;
    }

    private static string F(float v)
    {
        return v.ToString("R", CultureInfo.InvariantCulture);
    }

    // One line per frame, world units, invariant culture (always '.' decimals):
    // v5,frame,time,potX,potY,potVx,potVy,potAngVel,hammerDx,hammerDy,targetDx,targetDy,hammerContact,potContact,lastCmdSeq,lastCmdOk,paused,deaths,dying
    // paused: 0 = running, 1 = F8, 2 = window not focused, 3 = game menu open (Python sends no mouse input unless 0)
    // deaths: how many times the player has died (touched a RestartOnContact zone, e.g. the water) since the
    // game started. dying: 1 while the game's own death reset is pending (about 1 s), 0 otherwise.
    // hammer/target are relative to the pot. Missing values are written as NaN / -1.
    private void WritePythonData()
        {
            try
            {
                if (playerBodies == null || playerBodies.Length == 0 || potBody == null) return;

                Rigidbody2D pot = potBody;
                Vector2 potPos = pot.position;
                Vector2 potVel = pot.velocity;

                float hdx = 0, hdy = 0, tdx = 0, tdy = 0;
                float hammerAngle = 0;
                float hammerAngVel = Mathf.Clamp(playerBodies[5].angularVelocity, -360, 360);

                if (playerControl != null && playerControl.tip != null)
                {
                    Vector3 tip = playerControl.tip.position;
                    float fhdx = tip.x - potPos.x;
                    float fhdy = tip.y - potPos.y;
                    hdx = fhdx;
                    hdy = fhdy;
                    hammerAngle = Mathf.FloorToInt((Mathf.Atan2(fhdy, fhdx) * Mathf.Rad2Deg + 360f) % 360f);
                }
                if (playerControl != null && playerControl.fakeCursor != null)
                {
                    Vector3 cur = playerControl.fakeCursor.position;
                    tdx = cur.x - potPos.x;
                    tdy = cur.y - potPos.y;
                }
                int potContact = playerSounds != null ? (playerSounds.isTouching ? 1 : 0) : -1;

                string line = string.Join(",", new string[] {
                    STATE_VERSION,
                    Time.frameCount.ToString(CultureInfo.InvariantCulture),
                    F(Time.time),
                    F(potPos.x), F(potPos.y), F(potVel.x), F(potVel.y),
                    F(hammerAngle), F(hammerAngVel),
                    F(hdx), F(hdy), F(tdx), F(tdy),
                    HammerContact().ToString(CultureInfo.InvariantCulture),
                    potContact.ToString(CultureInfo.InvariantCulture),
                    lastCommandSeq.ToString(CultureInfo.InvariantCulture),
                    lastCommandOk.ToString(CultureInfo.InvariantCulture),
                    PauseState().ToString(CultureInfo.InvariantCulture),
                    deathCount.ToString(CultureInfo.InvariantCulture),
                    (wasDying ? 1 : 0).ToString(CultureInfo.InvariantCulture)
                }) + "\n";
                File.WriteAllText(stateFilePath, line);
            }
            catch (System.Exception e)
            {
                // Python may have the file open for a moment; don't spam the log every frame.
                if (Time.unscaledTime - lastWriteWarning > 5f)
                {
                    lastWriteWarning = Time.unscaledTime;
                    Logger.LogWarning("Could not write state file: " + e.Message);
                }
            }
        }

    // command.txt holds one line: "<seq>,<command>[,<args>]". A command runs once, when seq increases.
    //   save,<slot>               store all body positions/rotations in a named slot, also on disk
    //                             (agent_io/slots/<slot>.txt) so section starts survive a game restart
    //   reset,<slot>[,<dx>,<dy>]  teleport to a slot, shifted by (dx, dy) world units (start jitter),
    //                             velocities zeroed. Fails (lastCmdOk = 0) if the slot doesn't exist.
    //   resetat,<x>,<y>[,<dx>,<dy>]  put the pot at (x+dx, y+dy) in the template pose, upright, velocities
    //                             zeroed; nudged up until the pot clears terrain. Fails if it never clears.
    //   timescale,<x>             set Time.timeScale (experimental: check physics still behaves)
    private void ProcessCommands()
    {
        if (playerBodies == null) return;
        try
        {
            if (!File.Exists(commandFilePath)) return;
            DateTime w = File.GetLastWriteTimeUtc(commandFilePath);
            if (w == lastCommandWrite) return;
            string text = File.ReadAllText(commandFilePath).Trim();
            lastCommandWrite = w;
            string[] parts = text.Split(',');
            if (parts.Length < 2) return;
            long seq;
            if (!long.TryParse(parts[0].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out seq)) return;
            if (seq <= lastCommandSeq) return;
            string cmd = parts[1].Trim().ToLowerInvariant();
            string arg = parts.Length > 2 ? parts[2].Trim() : "default";
            bool ok = true;

            if (cmd == "save")
            {
                Vector3[] pos = new Vector3[playerBodies.Length];
                float[] rot = new float[playerBodies.Length];
                for (int i = 0; i < playerBodies.Length; i++)
                {
                    pos[i] = playerBodies[i].transform.position;
                    rot[i] = playerBodies[i].rotation;
                }
                slotPositions[arg] = pos;
                slotRotations[arg] = rot;
                WriteSlotFile(arg, pos, rot);
            }
            else if (cmd == "reset")
            {
                Vector3 offset = Vector3.zero;
                if (parts.Length > 4)
                {
                    offset.x = float.Parse(parts[3].Trim(), CultureInfo.InvariantCulture);
                    offset.y = float.Parse(parts[4].Trim(), CultureInfo.InvariantCulture);
                }
                if (!slotPositions.ContainsKey(arg)) ReadSlotFile(arg);
                if (slotPositions.ContainsKey(arg))
                {
                    ApplyPose(slotPositions[arg], slotRotations[arg], offset);
                }
                else
                {
                    ok = false;
                    Logger.LogWarning("reset: no slot '" + arg + "' in memory or in " + slotDir);
                }
            }
            else if (cmd == "resetat")
            {
                float x = float.Parse(parts[2].Trim(), CultureInfo.InvariantCulture);
                float y = float.Parse(parts[3].Trim(), CultureInfo.InvariantCulture);
                if (parts.Length > 5)
                {
                    x += float.Parse(parts[4].Trim(), CultureInfo.InvariantCulture);
                    y += float.Parse(parts[5].Trim(), CultureInfo.InvariantCulture);
                }
                ok = ResetAt(new Vector2(x, y));
            }
            else if (cmd == "timescale")
            {
                float ts;
                ok = float.TryParse(arg, NumberStyles.Float, CultureInfo.InvariantCulture, out ts);
                if (ok)
                {
                    desiredTimeScale = Mathf.Clamp(ts, 0f, 100f);
                    if (!pauseApplied && !menuWasOpen) Time.timeScale = desiredTimeScale;
                }
            }
            else
            {
                ok = false;
                Logger.LogWarning("Unknown command: " + text);
            }
            lastCommandOk = ok ? 1 : 0;
            lastCommandSeq = seq; // echoed in the state line so Python knows it ran
        }
        catch (System.Exception)
        {
            // Python may be mid-write; try again next frame.
            lastCommandWrite = DateTime.MinValue;
        }
    }

    // resetat: put the whole rig in the template pose, upright, with the pot at target.
    // Template = slot "_template" (save it with `save,_template` while standing normally);
    // if there is none, the current pose is captured as the template the first time.
    private bool ResetAt(Vector2 target)
    {
        if (potBody == null) return false;
        if (!slotPositions.ContainsKey(TEMPLATE_SLOT)) ReadSlotFile(TEMPLATE_SLOT);
        if (!slotPositions.ContainsKey(TEMPLATE_SLOT))
        {
            Vector3[] cur = new Vector3[playerBodies.Length];
            float[] curRot = new float[playerBodies.Length];
            for (int i = 0; i < playerBodies.Length; i++)
            {
                cur[i] = playerBodies[i].transform.position;
                curRot[i] = playerBodies[i].rotation;
            }
            slotPositions[TEMPLATE_SLOT] = cur;
            slotRotations[TEMPLATE_SLOT] = curRot;
            WriteSlotFile(TEMPLATE_SLOT, cur, curRot);
            Logger.LogInfo("resetat: no _template slot, captured the current pose as the template");
        }
        Vector3[] tp = slotPositions[TEMPLATE_SLOT];
        float[] tr = slotRotations[TEMPLATE_SLOT];
        if (tp.Length != playerBodies.Length) return false;

        // Rotate the template rigidly about the pot so the pot's rotation is 0 (upright),
        // then translate it so the pot sits at target. Rigid motion keeps every joint satisfied.
        Vector3 pivot = tp[potIdxResolved];
        float potRot = tr[potIdxResolved];
        Quaternion q = Quaternion.Euler(0f, 0f, -potRot);
        Vector3[] pos = new Vector3[tp.Length];
        float[] rot = new float[tp.Length];
        for (int i = 0; i < tp.Length; i++)
        {
            Vector3 rel = q * (tp[i] - pivot);
            pos[i] = new Vector3(target.x + rel.x, target.y + rel.y, tp[i].z);
            rot[i] = tr[i] - potRot;
        }

        float step = Mathf.Max(0.01f, potClearRadiusConfig.Value);
        for (int k = 0; k <= 40; k++)
        {
            ApplyPose(pos, rot, new Vector3(0f, k * step, 0f));
            if (!PotOverlapsWorld())
            {
                if (k > 0) Logger.LogInfo($"resetat: nudged up {k * step:F2} to clear terrain");
                return true;
            }
        }
        Logger.LogWarning($"resetat: pot still overlaps terrain {40 * step:F1} units above ({target.x}, {target.y})");
        return false;
    }

    private readonly Collider2D[] overlapBuffer = new Collider2D[16];

    private bool PotOverlapsWorld()
    {
        ContactFilter2D filter = new ContactFilter2D();
        filter.useTriggers = false;
        Transform root = playerRoot.transform;
        foreach (Collider2D own in playerRoot.GetComponentsInChildren<Collider2D>())
        {
            if (own.attachedRigidbody != potBody || own.isTrigger || !own.enabled) continue;
            int n = own.OverlapCollider(filter, overlapBuffer);
            for (int i = 0; i < n; i++)
                if (overlapBuffer[i] != null && !overlapBuffer[i].transform.IsChildOf(root)) return true;
        }
        return false;
    }

    private string SlotPath(string slot)
    {
        foreach (char c in Path.GetInvalidFileNameChars()) slot = slot.Replace(c, '_');
        return Path.Combine(slotDir, slot + ".txt");
    }

    // One line per body: x,y,z,rotation
    private void WriteSlotFile(string slot, Vector3[] pos, float[] rot)
    {
        string[] lines = new string[pos.Length];
        for (int i = 0; i < pos.Length; i++)
            lines[i] = F(pos[i].x) + "," + F(pos[i].y) + "," + F(pos[i].z) + "," + F(rot[i]);
        File.WriteAllLines(SlotPath(slot), lines);
    }

    private void ReadSlotFile(string slot)
    {
        string path = SlotPath(slot);
        if (!File.Exists(path)) return;
        string[] lines = File.ReadAllLines(path);
        if (lines.Length != playerBodies.Length)
        {
            Logger.LogWarning("Slot file " + path + " has " + lines.Length + " bodies, player has " + playerBodies.Length);
            return;
        }
        Vector3[] pos = new Vector3[lines.Length];
        float[] rot = new float[lines.Length];
        for (int i = 0; i < lines.Length; i++)
        {
            string[] v = lines[i].Split(',');
            pos[i] = new Vector3(float.Parse(v[0], CultureInfo.InvariantCulture),
                                 float.Parse(v[1], CultureInfo.InvariantCulture),
                                 float.Parse(v[2], CultureInfo.InvariantCulture));
            rot[i] = float.Parse(v[3], CultureInfo.InvariantCulture);
        }
        slotPositions[slot] = pos;
        slotRotations[slot] = rot;
    }

    private void ApplyPose(Vector3[] positions, float[] rotations)
    {
        ApplyPose(positions, rotations, Vector3.zero);
    }

    // The whole player moves rigidly by offset, so the pose stays valid; only the start spot shifts.
    private void ApplyPose(Vector3[] positions, float[] rotations, Vector3 offset)
    {
        for (int i = 0; i < playerBodies.Length && i < positions.Length; i++)
        {
            playerBodies[i].velocity = Vector2.zero;
            playerBodies[i].angularVelocity = 0f;
            playerBodies[i].transform.position = positions[i] + offset;
            playerBodies[i].position = positions[i] + offset;
            playerBodies[i].rotation = rotations[i];
        }
    }

    private void LoadCheckpoint()
    {
        ApplyPose(savedPositions, savedRotations);
        Logger.LogInfo("Checkpoint loaded!");
    }

    void OnApplicationFocus(bool hasFocus)
    {
        if (!hasFocus)
        {
            if (autoPauseConfig != null && autoPauseConfig.Value) focusPaused = true;
            focusRegainedAt = -1f;
        }
        else
        {
            focusRegainedAt = Time.unscaledTime;
        }
    }

    private void UpdateDeaths()
    {
        if (resettingField == null)
            resettingField = typeof(RestartOnContact).GetField("resetting", BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance);
        if (deathZones == null || Time.unscaledTime >= nextDeathZoneScan)
        {
            deathZones = FindObjectsOfType<RestartOnContact>(); // the scene can change; rescan now and then
            nextDeathZoneScan = Time.unscaledTime + 5f;
        }
        bool dying = false;
        if (resettingField != null)
        {
            foreach (RestartOnContact z in deathZones)
                if (z != null && (bool)resettingField.GetValue(z)) { dying = true; break; }
        }
        if (dying && !wasDying)
        {
            deathCount++;
            Logger.LogInfo("Player died (death #" + deathCount + ")");
        }
        wasDying = dying;
    }

    // 0 running, 1 F8, 2 window not focused, 3 the game's Escape menu is open.
    private void UpdateCursor()
    {
        bool lockIt = lockCursorConfig != null && lockCursorConfig.Value && playerControl != null
            && !menuWasOpen && !userPaused && !focusPaused && Application.isFocused;
        Cursor.lockState = lockIt ? CursorLockMode.Locked : CursorLockMode.None;
        Cursor.visible = !lockIt;
        if (lockIt || playerControl == null || PauseState() != 0) return;

        Vector3 m = UnityEngine.Input.mousePosition;
        float fx = edgeMarginConfig.Value * Screen.width, fy = edgeMarginConfig.Value * Screen.height;
        cursorSamples++;
        if (m.x < fx || m.x > Screen.width - fx || m.y < fy || m.y > Screen.height - fy) cursorNearEdge++;
        if (Time.unscaledTime >= nextEdgeLog)
        {
            if (nextEdgeLog > 0f && cursorSamples > 0)
                Logger.LogInfo("Cursor near a screen edge in " + cursorNearEdge + " of " + cursorSamples
                    + " frames (" + (100.0 * cursorNearEdge / cursorSamples).ToString("F1") + "%), now at ("
                    + (int)m.x + ", " + (int)m.y + ") of " + Screen.width + "x" + Screen.height);
            nextEdgeLog = Time.unscaledTime + 30f;
            cursorSamples = cursorNearEdge = 0;
        }
    }

    private int PauseState()
    {
        if (userPaused) return 1;
        if (menuWasOpen) return 3;
        if (focusPaused || !Application.isFocused) return 2;
        return 0;
    }

    // Only the in-game Escape menu counts: on the title screen the same "menu" object is the main
    // menu, and holding timeScale at 0 there would freeze it.
    private bool GameMenuOpen()
    {
        if (menuPauseConfig != null && !menuPauseConfig.Value) return false;
        if (playerControl == null) return false; // no player yet: title screen or loading
        if (UnityEngine.SceneManagement.SceneManager.GetActiveScene().name != "Mian") return false; // the game's own check
        if (Time.timeSinceLevelLoad <= 1.5f) return false; // the game ignores Escape this early too
        if (settingsManager == null && Time.unscaledTime >= nextMenuScan)
        {
            settingsManager = FindObjectOfType<SettingsManager>(); // exists only in the game scene
            nextMenuScan = Time.unscaledTime + 2f;
            if (menuField == null)
                menuField = typeof(SettingsManager).GetField("menu", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
        }
        if (settingsManager == null || menuField == null) return false;
        GameObject menu = menuField.GetValue(settingsManager) as GameObject;
        return menu != null && menu.activeSelf; // the same test ToggleMenu uses
    }

    // Only touch Time.timeScale when a pause state changes, except that the open menu always wins.
    private void UpdatePause()
    {
        if (focusPaused && Application.isFocused && focusRegainedAt >= 0f && Time.unscaledTime - focusRegainedAt > 1f)
            focusPaused = false;
        bool shouldPause = userPaused || focusPaused;

        bool menuOpen = GameMenuOpen();
        if (menuOpen != menuWasOpen)
        {
            Logger.LogInfo("Game menu " + (menuOpen ? "opened" : "closed") + ", Time.timeScale = " + Time.timeScale);
            menuWasOpen = menuOpen;
            // Closing the menu sets timeScale to 1. Keep our own pause, or our time scale, instead.
            if (!menuOpen) Time.timeScale = pauseApplied || shouldPause ? 0f : desiredTimeScale;
        }
        if (menuOpen && Time.timeScale != 0f)
        {
            if (Time.unscaledTime - lastMenuWarning > 5f)
            {
                lastMenuWarning = Time.unscaledTime;
                Logger.LogWarning("Time.timeScale was " + Time.timeScale + " with the game menu open; set back to 0");
            }
            Time.timeScale = 0f;
        }

        if (shouldPause && !pauseApplied)
        {
            Time.timeScale = 0f;
            pauseApplied = true;
        }
        else if (!shouldPause && pauseApplied)
        {
            if (!menuOpen) Time.timeScale = desiredTimeScale; // resuming under the open menu would unpause the game
            pauseApplied = false;
        }
    }

    void OnGUI()
    {
        if (pauseApplied || menuWasOpen)
        {
            if (pauseStyle == null)
            {
                pauseStyle = new GUIStyle();
                pauseStyle.fontSize = 28;
                pauseStyle.normal.textColor = Color.red;
            }
            string why = userPaused ? "F8 to resume" : menuWasOpen ? "game menu open, Escape to resume"
                : "resumes when the game window is focused";
            GUI.Label(new Rect(20, 50, 800, 40), "AGENT PAUSED (" + why + ")", pauseStyle);
        }
        string controls = $"[F1] Timer  [F2] Reset  [F3] Fly ({(isFlying ? "ON" : "OFF")})  [F5] Save Pos  [F6] Load Pos  [F7] Log bodies  [F8] Pause agent";
        GUI.Label(new Rect(20, 20, 600, 30), controls);

        if (playerBodies == null || gameCamera == null) return;
    }
}
