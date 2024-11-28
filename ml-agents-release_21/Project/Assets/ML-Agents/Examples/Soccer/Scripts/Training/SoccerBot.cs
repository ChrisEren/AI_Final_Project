using UnityEngine;

public abstract class SoccerBot : MonoBehaviour
{
    public Team team;
    public float kickPower = 2000f;
    public float rotateSpeed = 100f;

    protected float m_LateralSpeed;
    protected float m_ForwardSpeed;
    protected float m_KickPower;
    protected Rigidbody botRb;
    protected TrainingEnvController envController;
    protected GameObject ball;
    protected SoccerSettings soccerSettings;

    public Vector3 initialPos;
    public float rotSign;

    public enum Position
    {
        Striker,
        Goalie
    }

    public Position position;

    protected virtual void Start()
    {
        botRb = GetComponent<Rigidbody>();
        envController = GetComponentInParent<TrainingEnvController>();
        if (envController == null)
        {
            Debug.LogError($"{name}: TrainingEnvController is null! Bot will not act.");
            return;
        }

        ball = envController.ball;
        if (ball == null)
        {
            Debug.LogError($"{name}: Ball reference is null! Bot will not act.");
            return;
        }

        soccerSettings = FindObjectOfType<SoccerSettings>();

        SetTeamAndPosition();
        InitializeSpeedSettings();
    }

    public void InitializeSpeedSettings()
    {
        if (position == Position.Goalie)
        {
            m_LateralSpeed = 1.0f;
            m_ForwardSpeed = 1.0f;
        }
        else if (position == Position.Striker)
        {
            m_LateralSpeed = 0.3f;
            m_ForwardSpeed = 1.3f;
        }
    }

    protected void SetTeamAndPosition()
    {
        team = Team.Purple;
        initialPos = new Vector3(transform.position.x + 5f, .5f, transform.position.z);
        rotSign = -1f;
    }

    public abstract void FixedUpdateBot();

    protected void MoveTowards(Vector3 targetPosition)
    {
        Vector3 directionToTarget = (targetPosition - transform.position).normalized;
        Vector3 forward = Vector3.Project(directionToTarget, transform.forward);
        Vector3 right = Vector3.Project(directionToTarget, transform.right);

        Vector3 moveForce = forward.normalized * m_ForwardSpeed + right.normalized * m_LateralSpeed;

        if (soccerSettings != null)
        {
            botRb.AddForce(moveForce * soccerSettings.agentRunSpeed, ForceMode.VelocityChange);
        }
        else
        {
            botRb.AddForce(moveForce * 10f, ForceMode.VelocityChange); // 默認速度
        }

        m_KickPower = 1f;
    }

    protected void RotateTowards(Vector3 targetPosition)
    {
        Vector3 direction = (targetPosition - transform.position).normalized;
        Quaternion toRotation = Quaternion.LookRotation(direction, Vector3.up);
        transform.rotation = Quaternion.RotateTowards(transform.rotation, toRotation, rotateSpeed * Time.deltaTime);
    }

    protected virtual void OnCollisionEnter(Collision collision)
    {
        if (collision.gameObject.CompareTag("ball"))
        {
            var force = kickPower * m_KickPower;
            if (position == Position.Goalie)
            {
                force = kickPower;
            }
            var dir = collision.contacts[0].point - transform.position;
            dir = dir.normalized;
            collision.gameObject.GetComponent<Rigidbody>().AddForce(dir * force);
        }
    }

    public void ResetPosition(Vector3 position, Quaternion rotation)
    {
        transform.SetPositionAndRotation(position, rotation);
        botRb.velocity = Vector3.zero;
        botRb.angularVelocity = Vector3.zero;
    }
}
