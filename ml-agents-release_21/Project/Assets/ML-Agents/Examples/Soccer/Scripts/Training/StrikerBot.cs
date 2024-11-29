using UnityEngine;

public class StrikerBot : SoccerBot
{
    public float repositionDistance = 3f;

    public override void FixedUpdateBot()
    {
        if (ball == null || envController == null)
        {
            Debug.LogWarning($"{name}: Ball or EnvController is null! Action skipped.");
            return;
        }

        Vector3 ballPosition = ball.transform.position;
        Vector3 targetPosition;

        if (envController.IsInOwnHalf(ballPosition, team))
        {
            targetPosition = ballPosition; // 己方半場，追球
        }
        else
        {
            targetPosition = ballPosition +
                (envController.GetOpponentGoalPosition(team) - ballPosition).normalized * repositionDistance; // 瞄準射門點
        }

        MoveTowards(targetPosition);
        RotateTowards(ballPosition);
    }

}
