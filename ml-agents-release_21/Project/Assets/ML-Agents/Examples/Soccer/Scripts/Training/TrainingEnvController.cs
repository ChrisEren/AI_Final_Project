using System.Collections.Generic;
using Unity.MLAgents;
using UnityEngine;

public class TrainingEnvController : MonoBehaviour
{
    [System.Serializable]
    public class PlayerInfo
    {
        public AgentSoccers Agent;
        [HideInInspector]
        public Vector3 StartingPos;
        [HideInInspector]
        public Quaternion StartingRot;
        [HideInInspector]
        public Rigidbody Rb;
    }

    [System.Serializable]
    public class BotInfo
    {
        public SoccerBot Bot;
        [HideInInspector]
        public Vector3 StartingPos;
        [HideInInspector]
        public Quaternion StartingRot;
        [HideInInspector]
        public Rigidbody Rb;
    }

    [Tooltip("MaxEnvironmentSteps")]
    public int MaxEnvironmentSteps = 25000;

    public GameObject ball;
    [HideInInspector]
    public Rigidbody ballRb;
    private Vector3 m_BallStartingPos;

    // 場上 Agent 列表
    public List<PlayerInfo> AgentsList = new List<PlayerInfo>();

    // 場上 Bot 列表
    public List<BotInfo> BotsList = new List<BotInfo>();

    private SoccerSettings m_SoccerSettings;

    private SimpleMultiAgentGroup m_BlueAgentGroup;
    private SimpleMultiAgentGroup m_PurpleAgentGroup;

    private int m_ResetTimer;

    void Start()
    {
        m_SoccerSettings = FindObjectOfType<SoccerSettings>();
        m_BlueAgentGroup = new SimpleMultiAgentGroup();
        m_PurpleAgentGroup = new SimpleMultiAgentGroup();
        ballRb = ball.GetComponent<Rigidbody>();
        m_BallStartingPos = ball.transform.position;

        foreach (var item in AgentsList)
        {
            item.StartingPos = item.Agent.transform.position;
            item.StartingRot = item.Agent.transform.rotation;
            item.Rb = item.Agent.GetComponent<Rigidbody>();
            if (item.Agent.team == Team.Blue)
            {
                m_BlueAgentGroup.RegisterAgent(item.Agent);
            }
            else
            {
                m_PurpleAgentGroup.RegisterAgent(item.Agent);
            }
        }

        foreach (var item in BotsList)
        {
            item.StartingPos = item.Bot.transform.position;
            item.StartingRot = item.Bot.transform.rotation;
            item.Rb = item.Bot.GetComponent<Rigidbody>();
        }

        ResetScene();
    }

    void FixedUpdate()
    {
        m_ResetTimer += 1;
        if (m_ResetTimer >= MaxEnvironmentSteps && MaxEnvironmentSteps > 0)
        {
            m_BlueAgentGroup.GroupEpisodeInterrupted();
            m_PurpleAgentGroup.GroupEpisodeInterrupted();
            ResetScene();
        }

        foreach (var botInfo in BotsList)
        {
            botInfo.Bot.FixedUpdateBot();
        }

        // 檢查球是否在有效範圍內
        if (ball != null && !IsInValidRange(ball.transform.position))
        {
            ResetBall();
        }
    }

    public void ResetScene()
    {
        m_ResetTimer = 0;

        foreach (var item in AgentsList)
        {
            var randomPosX = Random.Range(-5f, 5f);
            var newStartPos = item.StartingPos + new Vector3(randomPosX, 0f, 0f);
            item.Agent.transform.SetPositionAndRotation(newStartPos, item.StartingRot);

            item.Rb.velocity = Vector3.zero;
            item.Rb.angularVelocity = Vector3.zero;
        }

        foreach (var item in BotsList)
        {
            var randomPosX = Random.Range(-5f, 5f);
            var newStartPos = item.StartingPos + new Vector3(randomPosX, 0f, 0f);
            item.Bot.transform.SetPositionAndRotation(newStartPos, item.StartingRot);

            item.Rb.velocity = Vector3.zero;
            item.Rb.angularVelocity = Vector3.zero;
        }

        ResetBall();
    }

    public void ResetBall()
    {
        ball.transform.position = m_BallStartingPos + Random.insideUnitSphere * 2f;
        ball.transform.position = new Vector3(ball.transform.position.x, 0.5f, ball.transform.position.z);
        ballRb.velocity = Vector3.zero;
        ballRb.angularVelocity = Vector3.zero;
    }

    public void GoalTouched(Team scoredTeam)
    {
        if (scoredTeam == Team.Blue)
        {
            m_BlueAgentGroup.AddGroupReward(1 - (float)m_ResetTimer / MaxEnvironmentSteps);
            m_PurpleAgentGroup.AddGroupReward(-1);
        }
        else
        {
            m_PurpleAgentGroup.AddGroupReward(1 - (float)m_ResetTimer / MaxEnvironmentSteps);
            m_BlueAgentGroup.AddGroupReward(-1);
        }

        // 記錄比賽結果，根據進球的位置判定勝負
        if (MatchRecorder.Instance != null)
        {
            Vector3 goalPosition = GetOpponentGoalPosition(scoredTeam);
            MatchRecorder.Instance.RecordGoal(goalPosition);
        }

        m_BlueAgentGroup.EndGroupEpisode();
        m_PurpleAgentGroup.EndGroupEpisode();
        ResetScene();
    }

    public bool IsInOwnHalf(Vector3 position, Team team)
    {
        return (team == Team.Blue && position.x < 0) || (team == Team.Purple && position.x > 0);
    }

    public Vector3 GetOwnGoalPosition(Team team)
    {
        return team == Team.Blue ? new Vector3(-15f, 0f, 0f) : new Vector3(15f, 0f, 0f);
    }

    public Vector3 GetOpponentGoalPosition(Team team)
    {
        return team == Team.Blue ? new Vector3(15f, 0f, 0f) : new Vector3(-15f, 0f, 0f);
    }

    private bool IsInValidRange(Vector3 position)
    {
        // 根據您的場地大小調整這些值
        return position.x > -20 && position.x < 20 &&
               position.y > 0 && position.y < 5 &&
               position.z > -10 && position.z < 10;
    }
}
