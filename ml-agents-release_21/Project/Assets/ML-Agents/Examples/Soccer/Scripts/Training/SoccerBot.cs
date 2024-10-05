using UnityEngine;

public abstract class SoccerBot : MonoBehaviour
{
    public Team team;
    public float moveSpeed = 5f;
    public float rotateSpeed = 100f;
    public float kickPower = 2000f;

    protected Rigidbody botRb;
    protected TrainingEnvController envController;
    protected GameObject ball;
    protected SoccerSettings soccerSettings;

    protected float m_KickPower;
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
        ball = envController?.ball;
        soccerSettings = FindObjectOfType<SoccerSettings>();
        if (soccerSettings != null)
        {
            moveSpeed = soccerSettings.agentRunSpeed;
        }

        SetTeamAndPosition();
    }

    protected void SetTeamAndPosition()
    {
        // Bot 總是屬於紫隊
        team = Team.Purple;
        initialPos = new Vector3(transform.position.x + 5f, .5f, transform.position.z);
        rotSign = -1f;

        if (position == Position.Goalie)
        {
            // 可以在這裡設置守門員特定的屬性
        }
        else if (position == Position.Striker)
        {
            // 可以在這裡設置前鋒特定的屬性
        }
    }

    public abstract void FixedUpdateBot();

    protected void MoveTowards(Vector3 targetPosition)
    {
        Vector3 moveDirection = (targetPosition - transform.position).normalized;
        botRb.AddForce(moveDirection * moveSpeed, ForceMode.VelocityChange);
        m_KickPower = 1f; // 設置踢球力度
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
