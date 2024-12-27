using UnityEngine;

public class SoccerBallController_Test : MonoBehaviour
{
    public GameObject area;
    [HideInInspector]
    public TestingEnvController testingEnvController;
    public string purpleGoalTag; //will be used to check if collided with purple goal
    public string blueGoalTag; //will be used to check if collided with blue goal

    void Start()
    {
        testingEnvController = area.GetComponent<TestingEnvController>();
    }

    void OnCollisionEnter(Collision col)
    {
        if (col.gameObject.CompareTag(purpleGoalTag)) //ball touched purple goal
        {
            testingEnvController.GoalTouched(Team.Blue);
        }
        if (col.gameObject.CompareTag(blueGoalTag)) //ball touched blue goal
        {
            testingEnvController.GoalTouched(Team.Purple);
        }
    }
}
