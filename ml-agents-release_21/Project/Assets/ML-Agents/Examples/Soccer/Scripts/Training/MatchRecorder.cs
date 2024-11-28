using UnityEngine;
using System.Collections.Generic;

public class MatchRecorder : MonoBehaviour
{
    public static MatchRecorder Instance { get; private set; }

    [SerializeField] private int agentsWins = 0;    // Blue team (ML Agents)
    [SerializeField] private int botsWins = 0;      // Purple team (Bots)
    [SerializeField] private int totalGames = 0;
    private const int MAX_GAMES = 100;

    private List<TrainingEnvController> envControllers = new List<TrainingEnvController>();

    void Awake()
    {
        // Singleton pattern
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
            Debug.LogError("MatchRecorder: No TrainingEnvController instances found!");
        }
    }

    public void RecordGoal(Vector3 goalPosition)
    {
        if (totalGames >= MAX_GAMES) return;

        // 球進入右側球門(x > 0)，藍隊(Agents)勝利
        // 球進入左側球門(x < 0)，紫隊(Bots)勝利
        if (goalPosition.x > 0)
        {
            agentsWins++;
        }
        else
        {
            botsWins++;
        }

        totalGames++;
        LogMatchStats();

        if (totalGames >= MAX_GAMES)
        {
            LogFinalResults();
        }

        // Reset all environments
        foreach (var envController in envControllers)
        {
            envController.ResetScene();
        }
    }

    private void LogMatchStats()
    {
        Debug.Log($"Match {totalGames}/100 - Agents (Blue): {agentsWins} wins, Bots (Purple): {botsWins} wins");
    }

    private void LogFinalResults()
    {
        string winner = agentsWins > botsWins ? "Agents (Blue)" :
                       agentsWins < botsWins ? "Bots (Purple)" : "Tie";

        Debug.Log($"=== Final Results after {MAX_GAMES} games ===");
        Debug.Log($"Agents (Blue): {agentsWins} wins ({(float)agentsWins / MAX_GAMES * 100:F1}%)");
        Debug.Log($"Bots (Purple): {botsWins} wins ({(float)botsWins / MAX_GAMES * 100:F1}%)");
        Debug.Log($"Winner: {winner}");
    }

    // Helper methods to get current stats
    public int GetAgentsWins() => agentsWins;
    public int GetBotsWins() => botsWins;
    public int GetTotalGames() => totalGames;
    public bool IsRecordingComplete() => totalGames >= MAX_GAMES;
}
