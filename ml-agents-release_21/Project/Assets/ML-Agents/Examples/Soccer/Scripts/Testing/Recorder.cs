using UnityEngine;
using System.Collections.Generic;

public class Recorder : MonoBehaviour
{
    public static Recorder Instance { get; private set; }

    [SerializeField] private int blueTeamWins = 0;
    [SerializeField] private int purpleTeamWins = 0;
    [SerializeField] private int totalGames = 0;
    private const int MAX_GAMES = 100;

    private TestingEnvController envController;

    void Awake()
    {
        if (Instance == null)
        {
            Instance = this;
            DontDestroyOnLoad(gameObject);
        }
        else
        {
            Destroy(gameObject);
        }
    }

    void Start()
    {
        envController = FindObjectOfType<TestingEnvController>();
    }

    public void RecordGoal(Vector3 goalPosition)
    {
        if (totalGames >= MAX_GAMES) return;

        if (goalPosition.x > 0)
        {
            purpleTeamWins++; // 右側球門被進球，藍隊獲勝
        }
        else if (goalPosition.x < 0)
        {
            blueTeamWins++; // 左側球門被進球，紫隊獲勝
        }

        totalGames++;

        if (totalGames >= MAX_GAMES)
        {
            LogFinalResults();
        }

        envController?.ResetScene();
    }

    private void LogFinalResults()
    {
        string winner = blueTeamWins > purpleTeamWins ? "藍隊" :
                       purpleTeamWins > blueTeamWins ? "紫隊" : "平局";

        Debug.Log($"=== 最終結果 ===");
        Debug.Log($"藍隊勝場: {blueTeamWins} ({(float)blueTeamWins / MAX_GAMES * 100:F1}%)");
        Debug.Log($"紫隊勝場: {purpleTeamWins} ({(float)purpleTeamWins / MAX_GAMES * 100:F1}%)");
        Debug.Log($"勝者: {winner}");
    }

    public int GetBlueTeamWins() => blueTeamWins;
    public int GetPurpleTeamWins() => purpleTeamWins;
    public int GetTotalGames() => totalGames;
    public bool IsRecordingComplete() => totalGames >= MAX_GAMES;
}
