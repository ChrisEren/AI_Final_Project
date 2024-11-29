using Google.Protobuf.WellKnownTypes;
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

    public List<PlayerInfo> AgentsList = new List<PlayerInfo>();
    public List<BotInfo> BotsList = new List<BotInfo>();

    private SoccerSettings m_SoccerSettings;

    private SimpleMultiAgentGroup m_BlueAgentGroup;
    private SimpleMultiAgentGroup m_PurpleAgentGroup;

    private int m_ResetTimer;

    private float fieldMinX = -1650f;
    private float fieldMaxX = 1650f;
    private float fieldMinZ = -610f;
    private float fieldMaxZ = 610f;

    [HideInInspector]
    public int environmentIndex;

    private static int globalEnvironmentIndex = 0;

    void Awake()
    {
        environmentIndex = globalEnvironmentIndex++;
    }

    void Start()
    {
        m_SoccerSettings = FindObjectOfType<SoccerSettings>();
        m_BlueAgentGroup = new SimpleMultiAgentGroup();
        m_PurpleAgentGroup = new SimpleMultiAgentGroup();
        ballRb = ball.GetComponent<Rigidbody>();
        m_BallStartingPos = ball.transform.localPosition;

        foreach (var item in AgentsList)
        {
            item.StartingPos = item.Agent.transform.localPosition;
            item.StartingRot = item.Agent.transform.localRotation;
            item.Rb = item.Agent.GetComponent<Rigidbody>();

            if (item.Agent.team == Team.Blue)
            {
                m_BlueAgentGroup.RegisterAgent(item.Agent);
                //Debug.Log($"Agent {item.Agent.name} registered to Blue team.");
            }
            else if (item.Agent.team == Team.Purple)
            {
                m_PurpleAgentGroup.RegisterAgent(item.Agent);
                //Debug.Log($"Agent {item.Agent.name} registered to Purple team.");
            }
        }

        foreach (var item in BotsList)
        {
            item.StartingPos = item.Bot.transform.localPosition;
            item.StartingRot = item.Bot.transform.localRotation;
            item.Rb = item.Bot.GetComponent<Rigidbody>();

            //if (item.Bot.team == Team.Blue)
            //{
            //    Debug.Log($"Bot {item.Bot.name} registered to Blue team.");
            //}
            //else if (item.Bot.team == Team.Purple)
            //{
            //    Debug.Log($"Bot {item.Bot.name} registered to Purple team.");
            //}
            //else
            //{
            //    Debug.LogWarning($"Bot {item.Bot.name} has an undefined team!");
            //}

            // 確保 Bot 的速度設置完成
            //item.Bot.InitializeSpeedSettings();
        }

        ResetScene();
    }


    void FixedUpdate()
    {
        m_ResetTimer += 1;

        if (ball != null && !IsInValidRange(ball.transform.localPosition))
        {
            ResetBall();
        }

        // 確保所有的 Bot 都執行行動
        foreach (var botInfo in BotsList)
        {
            botInfo.Bot?.FixedUpdateBot();
        }

        if (m_ResetTimer >= MaxEnvironmentSteps && MaxEnvironmentSteps > 0)
        {
            m_BlueAgentGroup.GroupEpisodeInterrupted();
            m_PurpleAgentGroup.GroupEpisodeInterrupted();
            ResetScene();
        }
    }

    public void ResetScene()
    {
        m_ResetTimer = 0;

        foreach (var item in AgentsList)
        {
            var randomPosX = Random.Range(-5f, 5f);
            var newLocalPos = item.StartingPos + new Vector3(randomPosX, 0f, 0f);

            newLocalPos.x = Mathf.Clamp(newLocalPos.x, -15f, 15f);
            newLocalPos.z = Mathf.Clamp(newLocalPos.z, -5f, 5f);

            item.Agent.transform.localPosition = newLocalPos;
            item.Agent.transform.localRotation = item.StartingRot;

            item.Rb.velocity = Vector3.zero;
            item.Rb.angularVelocity = Vector3.zero;
        }

        foreach (var item in BotsList)
        {
            var randomPosX = Random.Range(-5f, 5f);
            var newLocalPos = item.StartingPos + new Vector3(randomPosX, 0f, 0f);

            newLocalPos.x = Mathf.Clamp(newLocalPos.x, -15f, 15f);
            newLocalPos.z = Mathf.Clamp(newLocalPos.z, -5f, 5f);

            item.Bot.transform.localPosition = newLocalPos;
            item.Bot.transform.localRotation = item.StartingRot;

            item.Rb.velocity = Vector3.zero;
            item.Rb.angularVelocity = Vector3.zero;
        }

        ResetBall();
    }

    public void ResetBall()
    {
        ball.transform.localPosition = m_BallStartingPos + Random.insideUnitSphere * 2f;
        ball.transform.localPosition = new Vector3(ball.transform.localPosition.x, 0.5f, ball.transform.localPosition.z);
        ballRb.velocity = Vector3.zero;
        ballRb.angularVelocity = Vector3.zero;
    }

    public Vector3 GetOwnGoalPosition(Team team)
    {
        return team == Team.Blue ? new Vector3(-15f, 0f, 0f) : new Vector3(15f, 0f, 0f);
    }

    public Vector3 GetOpponentGoalPosition(Team team)
    {
        return team == Team.Blue ? new Vector3(15f, 0f, 0f) : new Vector3(-15f, 0f, 0f);
    }

    public bool IsInOwnHalf(Vector3 position, Team team)
    {
        return (team == Team.Blue && position.x < 0) || (team == Team.Purple && position.x > 0);
    }

    private bool IsInValidRange(Vector3 localPosition)
    {
        return localPosition.x >= -1650f && localPosition.x <= 1650f &&
               localPosition.z >= -610f && localPosition.z <= 610f &&
               localPosition.y > 0 && localPosition.y < 200;
    }

    public void GoalTouched(Team scoredTeam)
    {
        if (scoredTeam == Team.Blue)
        {
            MatchRecorder.Instance.RecordGoal(GetOpponentGoalPosition(Team.Purple));
            m_BlueAgentGroup.AddGroupReward(1 - (float)m_ResetTimer / MaxEnvironmentSteps);
            m_PurpleAgentGroup.AddGroupReward(-1);
        }
        else
        {
            MatchRecorder.Instance.RecordGoal(GetOpponentGoalPosition(Team.Blue));
            m_PurpleAgentGroup.AddGroupReward(1 - (float)m_ResetTimer / MaxEnvironmentSteps);
            m_BlueAgentGroup.AddGroupReward(-1);
        }

        m_BlueAgentGroup.EndGroupEpisode();
        m_PurpleAgentGroup.EndGroupEpisode();
        ResetScene();
    }

    public Vector3 ClampToField(Vector3 position)
    {
        float clampedX = Mathf.Clamp(position.x, fieldMinX, fieldMaxX);
        float clampedZ = Mathf.Clamp(position.z, fieldMinZ, fieldMaxZ);
        return new Vector3(clampedX, position.y, clampedZ);
    }
}
