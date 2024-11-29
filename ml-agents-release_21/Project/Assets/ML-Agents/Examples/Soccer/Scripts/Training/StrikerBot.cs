using UnityEngine;

public class StrikerBot : SoccerBot
{
    public float repositionDistance = 20f;

    public override void FixedUpdateBot()
    {
        if (ball == null || envController == null)
        {
            Debug.LogWarning($"{name}: Ball or EnvController is null! Action skipped.");
            return;
        }

        Vector3 ballPosition = ball.transform.position;
        Vector3 targetPosition;

        // 確定前鋒的目標位置
        if (envController.IsInOwnHalf(ballPosition, team))
        {
            // 己方半場，直接追球
            targetPosition = ballPosition;
        }
        else
        {
            // 對方半場，瞄準射門點，並檢查是否需要調整
            targetPosition = CalculateAdjustedTargetPosition(ballPosition);
        }

        // 移動與旋轉
        MoveTowards(targetPosition);
        RotateTowards(ballPosition);
    }

    private Vector3 CalculateAdjustedTargetPosition(Vector3 ballPosition)
    {
        Vector3 goalPosition = envController.GetOpponentGoalPosition(team);
        Vector3 directionToGoal = (goalPosition - ballPosition).normalized;

        // 計算偏移的目標位置
        Vector3 potentialTarget = ballPosition + directionToGoal * repositionDistance;

        // 確保目標位置在場地內有效區域
        potentialTarget = envController.ClampToField(potentialTarget);

        // 若目標方向與球方向無法形成有效進攻角度，進行側向調整
        if (Vector3.Dot((potentialTarget - transform.position).normalized, transform.forward) < 0.5f)
        {
            potentialTarget += transform.right * repositionDistance * 0.5f;
        }

        return potentialTarget;
    }
}
