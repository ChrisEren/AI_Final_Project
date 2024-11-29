using UnityEngine;

public class GoalkeeperBot : SoccerBot
{
    public float goalieRange = 4f; // 降低守門範圍

    public override void FixedUpdateBot()
    {
        if (ball == null || envController == null) return;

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

        // 加入隨機偏移
        float randomOffset = Random.Range(-0.5f, 0.5f);
        Vector3 goalLinePosition = ownGoalPosition +
            Vector3.ProjectOnPlane(goalToBall, Vector3.right).normalized * (goalieRange + randomOffset);

        // 限制守門員在球門區域內移動
        goalLinePosition.x = ownGoalPosition.x;
        goalLinePosition.z = Mathf.Clamp(goalLinePosition.z, ownGoalPosition.z - 3f, ownGoalPosition.z + 3f);

        // 調整向前衝的條件
        if (Vector3.Distance(ballPosition, ownGoalPosition) < 8f &&
            Mathf.Abs(ballPosition.x - ownGoalPosition.x) < 4f)
        {
            goalLinePosition += (ballPosition - ownGoalPosition).normalized * 1.5f;
        }

        return goalLinePosition;
    }
}
