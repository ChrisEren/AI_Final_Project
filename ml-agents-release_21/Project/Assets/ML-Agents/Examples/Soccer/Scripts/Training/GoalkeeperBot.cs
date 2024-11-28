using UnityEngine;

public class GoalkeeperBot : SoccerBot
{
    public float goalieRange = 5f;

    public override void FixedUpdateBot()
    {
        if (ball == null || envController == null)
        {
            Debug.LogWarning($"{name}: Ball or EnvController is null! Action skipped.");
            return;
        }

        Vector3 ballPosition = ball.transform.position;
        Vector3 ownGoalPosition = envController.GetOwnGoalPosition(team);

        Vector3 goalieIdealPos = CalculateIdealPosition(ballPosition, ownGoalPosition);

        MoveTowards(goalieIdealPos);
        RotateTowards(ballPosition);
    }


    private Vector3 CalculateIdealPosition(Vector3 ballPosition, Vector3 ownGoalPosition)
    {
        Vector3 goalToBall = ballPosition - ownGoalPosition;
        goalToBall.y = 0; // 忽略垂直差異

        Vector3 goalLinePosition = ownGoalPosition + Vector3.ProjectOnPlane(goalToBall, Vector3.right).normalized * goalieRange;

        goalLinePosition.x = ownGoalPosition.x;
        goalLinePosition.z = Mathf.Clamp(goalLinePosition.z, ownGoalPosition.z - 3.5f, ownGoalPosition.z + 3.5f);

        if (Vector3.Distance(ballPosition, ownGoalPosition) < 10f &&
            Mathf.Abs(ballPosition.x - ownGoalPosition.x) < 5f)
        {
            goalLinePosition += (ballPosition - ownGoalPosition).normalized * 2f;
        }

        return goalLinePosition;
    }
}
