using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using UnityEngine;
using BepInEx;

[BepInPlugin("com.yourname.goi.timercheckpoint", "GOI Timer & Checkpoints", "1.0.0")]
public class TimerCheckpointMod : BaseUnityPlugin
{
    private GUIStyle timerStyle;
    private GUIStyle pointStyle;

    // Player & Camera references
    private PlayerControl playerControl;
    private GameObject playerRoot;
    private Rigidbody2D[] playerBodies;
    private Camera gameCamera;

    // Checkpoint variables
    private Vector3[] savedPositions;
    private float[] savedRotations;
    private bool hasCheckpoint = false;

    // Fly hack variables
    private bool isFlying = false;
    private float flySpeed = 15f;
    private float boostMultiplier = 3f;

    // Path / Line variables
    private List<Vector2> pathPoints = new List<Vector2>();
    private List<Vector2> originalPathPoints = new List<Vector2>();
    private bool isRecordingPath = false;
    private float recordSpacing = 1.5f; // World units between recorded points
    private LineRenderer lineRenderer;
    private LineRenderer goalRadiusRenderer;
    private float goalRadius = 1f;
    private int circleSegments = 48;
    private string pathFilePath = @"C:\Users\jacob\Documents\CS-530\path.txt";

    void Start()
    {
        timerStyle = new GUIStyle();
        timerStyle.fontSize = 16;
        timerStyle.normal.textColor = Color.yellow;

        pointStyle = new GUIStyle();
        pointStyle.fontSize = 12;
        pointStyle.normal.textColor = Color.cyan;

        SetupLineRenderer();
    }

    private void SetupLineRenderer()
    {
        GameObject lineObj = new GameObject("RL_GuideLine");
        DontDestroyOnLoad(lineObj);

        lineRenderer = lineObj.AddComponent<LineRenderer>();
        lineRenderer.material = new Material(Shader.Find("Sprites/Default"));
        lineRenderer.startWidth = 0.15f;
        lineRenderer.endWidth = 0.15f;
        lineRenderer.startColor = Color.green;
        lineRenderer.endColor = Color.cyan;
        lineRenderer.sortingOrder = 100; // Draw on top of background
        lineRenderer.positionCount = 0;

        // Goal radius circle around the last point
        GameObject circleObj = new GameObject("RL_GoalRadius");
        DontDestroyOnLoad(circleObj);

        goalRadiusRenderer = circleObj.AddComponent<LineRenderer>();
        goalRadiusRenderer.material = new Material(Shader.Find("Sprites/Default"));
        goalRadiusRenderer.startWidth = 0.12f;
        goalRadiusRenderer.endWidth = 0.12f;
        goalRadiusRenderer.startColor = Color.yellow;
        goalRadiusRenderer.endColor = Color.yellow;
        goalRadiusRenderer.loop = true;
        goalRadiusRenderer.sortingOrder = 101;
        goalRadiusRenderer.positionCount = 0;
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
            }
        }

        Cursor.lockState = CursorLockMode.None;
        Cursor.visible = true;

        if (gameCamera == null && playerBodies != null && playerBodies.Length > 0)
        {
            gameCamera = FindGameplayCamera(playerBodies[0].position);
        }

        WritePythonData();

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

        // --- PATH / LINE HOTKEYS ---

        // F7: Toggle Path Recording
        if (UnityEngine.Input.GetKeyDown(KeyCode.F7) && playerBodies != null)
        {
            isRecordingPath = !isRecordingPath;
            Logger.LogInfo("Path Recording: " + (isRecordingPath ? "ON" : "OFF"));
        }

        // Sample points while recording
        if (isRecordingPath && playerBodies != null && playerBodies.Length > 1)
        {
            Vector2 currentPos = playerBodies[1].position;
            if (pathPoints.Count == 0 || Vector2.Distance(pathPoints[pathPoints.Count - 1], currentPos) >= recordSpacing)
            {
                pathPoints.Add(currentPos);
                originalPathPoints.Add(currentPos);
                UpdateLineVisual();
            }
        }

        // F8: Halve Waypoints (keeps start & end)
        if (UnityEngine.Input.GetKeyDown(KeyCode.F8))
        {
            HalvePathPoints();
        }

        // F9: Save Path to File for Python
        if (UnityEngine.Input.GetKeyDown(KeyCode.F9))
        {
            SavePathToFile();
        }

        // F10: Clear Path
        if (UnityEngine.Input.GetKeyDown(KeyCode.F10))
        {
            pathPoints.Clear();
            originalPathPoints.Clear();
            isRecordingPath = false;
            UpdateLineVisual();
            Logger.LogInfo("Path cleared.");
        }

        // F11: Restore Original Path (Undo F8)
        if (UnityEngine.Input.GetKeyDown(KeyCode.F11) && originalPathPoints.Count > 0)
        {
            pathPoints = new List<Vector2>(originalPathPoints);
            UpdateLineVisual();
            Logger.LogInfo($"Original path restored! Waypoints: {pathPoints.Count}");
        }

        // F12: Load Path from File
        if (UnityEngine.Input.GetKeyDown(KeyCode.F12))
        {
            LoadPathFromFile();
        }
    }

    private void HalvePathPoints()
    {
        if (pathPoints.Count <= 2) return;

        List<Vector2> halved = new List<Vector2>();
        for (int i = 0; i < pathPoints.Count; i += 2)
        {
            halved.Add(pathPoints[i]);
        }

        // Always preserve the final goal point
        Vector2 lastPoint = pathPoints[pathPoints.Count - 1];
        if (halved[halved.Count - 1] != lastPoint)
        {
            halved.Add(lastPoint);
        }

        pathPoints = halved;
        UpdateLineVisual();
        Logger.LogInfo($"Path halved! Remaining waypoints: {pathPoints.Count}");
    }

    private void UpdateLineVisual()
    {
        if (lineRenderer != null)
        {
            lineRenderer.positionCount = pathPoints.Count;
            for (int i = 0; i < pathPoints.Count; i++)
            {
                // Z = -1f ensures the line renders in front of 2D world geometry
                lineRenderer.SetPosition(i, new Vector3(pathPoints[i].x, pathPoints[i].y, -1f));
            }
        }

        if (goalRadiusRenderer != null)
        {
            if (pathPoints.Count == 0)
            {
                goalRadiusRenderer.positionCount = 0;
            }
            else
            {
                Vector2 center = pathPoints[pathPoints.Count - 1];
                goalRadiusRenderer.positionCount = circleSegments;
                float angleStep = 2f * Mathf.PI / circleSegments;

                for (int i = 0; i < circleSegments; i++)
                {
                    float angle = i * angleStep;
                    float x = center.x + Mathf.Cos(angle) * goalRadius;
                    float y = center.y + Mathf.Sin(angle) * goalRadius;
                    goalRadiusRenderer.SetPosition(i, new Vector3(x, y, -1f));
                }
            }
        }
    }

    private void SavePathToFile()
    {
        try
        {
            using (StreamWriter sw = new StreamWriter(pathFilePath))
            {
                foreach (Vector2 pt in pathPoints)
                {
                    sw.WriteLine($"{pt.x:F3}, {pt.y:F3}");
                }
            }
            Logger.LogInfo($"Saved {pathPoints.Count} waypoints to {pathFilePath}");
        }
        catch (Exception e)
        {
            Logger.LogWarning("Could not save path file: " + e.Message);
        }
    }

    private void LoadPathFromFile()
    {
        if (!File.Exists(pathFilePath))
        {
            Logger.LogWarning("No saved path file found at: " + pathFilePath);
            return;
        }

        try
        {
            List<Vector2> loadedPoints = new List<Vector2>();
            string[] lines = File.ReadAllLines(pathFilePath);

            foreach (string line in lines)
            {
                string[] parts = line.Split(',');
                if (parts.Length == 2 &&
                    float.TryParse(parts[0].Trim(), out float x) &&
                    float.TryParse(parts[1].Trim(), out float y))
                {
                    loadedPoints.Add(new Vector2(x, y));
                }
            }

            pathPoints = new List<Vector2>(loadedPoints);
            originalPathPoints = new List<Vector2>(loadedPoints);
            isRecordingPath = false;
            UpdateLineVisual();
            Logger.LogInfo($"Loaded {pathPoints.Count} waypoints from {pathFilePath}");
        }
        catch (Exception e)
        {
            Logger.LogWarning("Could not load path file: " + e.Message);
        }
    }

    private void EnableTrackpadMode(PlayerControl pc)
    {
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
        var camCtrl = FindObjectOfType<CameraControl>();
        if (camCtrl != null)
        {
            Camera c = camCtrl.GetComponent<Camera>();
            if (c != null) return c;
            c = camCtrl.GetComponentInChildren<Camera>();
            if (c != null) return c;
        }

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

    private void WritePythonData()
    {
        string filePath = @"C:\Users\jacob\Documents\CS-530\storage.txt";

        try
        {
            if (playerBodies == null || playerBodies.Length == 0 || gameCamera == null) return;

            Vector3 worldPos = playerBodies[1].position;
            Vector3 screenPos = gameCamera.WorldToScreenPoint(worldPos);

            float screenX = screenPos.x;
            float screenY = Screen.height - screenPos.y;

            string customText = $"{screenX:F2}, {screenY:F2}, {(int)playerBodies[1].velocity.x}, {(int)playerBodies[1].velocity.y}, {(int)playerBodies[5].angularVelocity}";
            File.WriteAllText(filePath, customText);
        }
        catch (System.Exception e)
        {
            Logger.LogWarning("Could not write pot screen position to storage file: " + e.Message);
        }
    }

    private void LoadCheckpoint()
    {
        for (int i = 0; i < playerBodies.Length; i++)
        {
            playerBodies[i].velocity = Vector2.zero;
            playerBodies[i].angularVelocity = 0f;

            playerBodies[i].transform.position = savedPositions[i];
            playerBodies[i].position = savedPositions[i];
            playerBodies[i].rotation = savedRotations[i];
        }

        Logger.LogInfo("Checkpoint loaded!");
    }

    void OnGUI()
    {
        string controls = $"[F3] Fly ({(isFlying ? "ON" : "OFF")})  [F5] Save Pos  [F6] Load Pos";
        string pathControls = $"[F7] Rec ({(isRecordingPath ? "REC" : "OFF")})  [F8] Halve ({pathPoints.Count} pts)  [F9] Export  [F10] Clear  [F11] Undo  [F12] Load";

        GUI.Label(new Rect(20, 20, 850, 25), controls);
        GUI.Label(new Rect(20, 42, 850, 25), pathControls);

        if (playerBodies == null || gameCamera == null) return;

        // Draw numbered markers on each waypoint in screen space
        for (int i = 0; i < pathPoints.Count; i++)
        {
            Vector3 sp = gameCamera.WorldToScreenPoint(pathPoints[i]);
            if (sp.z > 0)
            {
                float guiY = Screen.height - sp.y;
                GUI.Label(new Rect(sp.x - 15, guiY - 10, 30, 20), $"•{i}", pointStyle);
            }
        }
    }
}