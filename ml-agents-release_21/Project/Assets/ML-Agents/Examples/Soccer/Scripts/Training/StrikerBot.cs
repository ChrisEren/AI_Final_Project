using UnityEngine;

public class StrikerBot : SoccerBot
{
    public float repositionDistance = 5f; // 增加重新定位距離

    public override void FixedUpdateBot()
    {
        if (ball == null || envController == null) return;

        Vector3 ballPosition = ball.transform.position;
        Vector3 opponentGoalPosition = envController.GetOpponentGoalPosition(team);

        Vector3 targetPosition = CalculateTargetPosition(ballPosition, opponentGoalPosition);

        MoveTowards(targetPosition);
        RotateTowards(ballPosition);
    }

    private Vector3 CalculateTargetPosition(Vector3 ballPosition, Vector3 opponentGoalPosition)
    {
        // 加入隨機偏移
        Vector3 randomOffset = new Vector3(Random.Range(-1f, 1f), 0, Random.Range(-1f, 1f));

        // 檢查是否在球門和球之間
        Vector3 goalToBall = ballPosition - opponentGoalPosition;
        Vector3 goalToBot = transform.position - opponentGoalPosition;
        float goalToBallDistance = goalToBall.magnitude;
        float goalToBotDistance = goalToBot.magnitude;
        float dotProduct = Vector3.Dot(goalToBall.normalized, goalToBot.normalized);

        if (dotProduct > 0.95f && goalToBotDistance < goalToBallDistance)
        {
            // 需要重新定位
            Vector3 perpendicularDirection = Vector3.Cross(goalToBall.normalized, Vector3.up).normalized;

            if (Vector3.Dot(perpendicularDirection, transform.position - ballPosition) < 0)
            {
                perpendicularDirection = -perpendicularDirection;
            }

            return ballPosition + goalToBall.normalized * repositionDistance +
                   perpendicularDirection * repositionDistance + randomOffset;
        }
        else if (envController.IsInOwnHalf(ballPosition, team))
        {
            // 在己方半場，加入隨機性移動到球的位置
            return ballPosition + randomOffset;
        }
        else
        {
            // 在對方半場，射門位置加入隨機性
            return ballPosition + (opponentGoalPosition - ballPosition).normalized * 2f + randomOffset;
        }
    }
}
