using UnityEngine;

public class StrikerBot : SoccerBot
{
    public float repositionDistance = 3f; // 重新定位的距離

    public override void FixedUpdateBot()
    {
        if (ball == null || envController == null) return;

        Vector3 ballPosition = ball.transform.position;
        Vector3 opponentGoalPosition = envController.GetOpponentGoalPosition(team);

        Vector3 targetPosition;

        // 檢查前鋒是否在球門和球之間
        Vector3 goalToBall = ballPosition - opponentGoalPosition;
        Vector3 goalToBot = transform.position - opponentGoalPosition;
        float goalToBallDistance = goalToBall.magnitude;
        float goalToBotDistance = goalToBot.magnitude;
        float dotProduct = Vector3.Dot(goalToBall.normalized, goalToBot.normalized);

        if (dotProduct > 0.95f && goalToBotDistance < goalToBallDistance)
        {
            // 前鋒在球門和球之間，需要重新定位
            Vector3 perpendicularDirection = Vector3.Cross(goalToBall.normalized, Vector3.up).normalized;

            // 選擇重新定位的方向（這裡選擇向左或向右，取決於哪個方向距離球更近）
            if (Vector3.Dot(perpendicularDirection, transform.position - ballPosition) < 0)
            {
                perpendicularDirection = -perpendicularDirection;
            }

            // 計算新的目標位置
            targetPosition = ballPosition + goalToBall.normalized * repositionDistance + perpendicularDirection * repositionDistance;
        }
        else if (envController.IsInOwnHalf(ballPosition, team))
        {
            // 在己方半場，直接向球移動
            targetPosition = ballPosition;
        }
        else
        {
            // 在對方半場，尋找射門位置
            targetPosition = ballPosition + (opponentGoalPosition - ballPosition).normalized * 2f;
        }

        MoveTowards(targetPosition);
        RotateTowards(ballPosition);
    }
}
