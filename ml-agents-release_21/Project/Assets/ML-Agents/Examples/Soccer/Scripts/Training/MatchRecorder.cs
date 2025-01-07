using UnityEngine;
using System.Collections.Generic;

public class MatchRecorder : MonoBehaviour
{
    public static MatchRecorder Instance { get; private set; }

    [SerializeField] private int blueTeamWins = 0;   // 藍隊勝場
    [SerializeField] private int purpleTeamWins = 0; // 紫隊勝場
    [SerializeField] private int totalGames = 0;
    private const int MAX_GAMES = 100;

    private List<TrainingEnvController> envControllers = new List<TrainingEnvController>();

    void Awake()
    {
        // 確保Singleton模式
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
        envControllers.AddRange(FindObjectsOfType<TrainingEnvController>());
        if (envControllers.Count == 0)
        {
            Debug.LogError("MatchRecorder: 未找到任何TrainingEnvController實例！");
        }
    }

    public void RecordGoal(Vector3 goalPosition)
    {
        if (totalGames >= MAX_GAMES) return;

        // 修正邏輯：球進入右側球門(x > 0)，藍隊得分；球進入左側球門(x < 0)，紫隊得分
        if (goalPosition.x > 0)
        {
            purpleTeamWins++; // 紫色球門被進球，藍隊獲勝
        }
        else if (goalPosition.x < 0)
        {
            blueTeamWins++; // 藍色球門被進球，紫隊獲勝
        }

        totalGames++;
        LogMatchStats();

        if (totalGames >= MAX_GAMES)
        {
            LogFinalResults();
        }

        // 重置所有場景
        foreach (var envController in envControllers)
        {
            envController.ResetScene();
        }
    }


    private void LogMatchStats()
    {
        Debug.Log($"場次 {totalGames}/{MAX_GAMES} - 藍隊勝場: {blueTeamWins}, 紫隊勝場: {purpleTeamWins}");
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
