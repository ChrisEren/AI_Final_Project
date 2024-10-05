using UnityEngine;

public class GoalkeeperBot : SoccerBot
{
    public float goalieRange = 5f;

    public override void FixedUpdateBot()
    {
        if (ball == null || envController == null) return;

        Vector3 ballPosition = ball.transform.position;
        Vector3 ownGoalPosition = envController.GetOwnGoalPosition(team);

        // 計算在球門線上的理想位置
        Vector3 goalieIdealPos = CalculateIdealPosition(ballPosition, ownGoalPosition);

        MoveTowards(goalieIdealPos);
        RotateTowards(ballPosition);
    }

    private Vector3 CalculateIdealPosition(Vector3 ballPosition, Vector3 ownGoalPosition)
    {
        Vector3 goalToBall = ballPosition - ownGoalPosition;
        goalToBall.y = 0; // 忽略垂直差異

        // 計算球門線上的位置
        Vector3 goalLinePosition = ownGoalPosition + Vector3.ProjectOnPlane(goalToBall, Vector3.right).normalized * goalieRange;

        // 限制守門員在球門區域內移動
        goalLinePosition.x = ownGoalPosition.x; // 確保守門員在球門線上
        goalLinePosition.z = Mathf.Clamp(goalLinePosition.z, ownGoalPosition.z - 3.5f, ownGoalPosition.z + 3.5f);

        // 如果球靠近，稍微向前移動
        if (Vector3.Distance(ballPosition, ownGoalPosition) < 10f &&
            Mathf.Abs(ballPosition.x - ownGoalPosition.x) < 5f)
        {
            goalLinePosition += (ballPosition - ownGoalPosition).normalized * 2f;
        }

        return goalLinePosition;
    }
}
