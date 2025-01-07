using UnityEngine;

public class SoccerBallController : MonoBehaviour
{
    public GameObject area;
    [HideInInspector]
    //public SoccerEnvController envController;
    public TrainingEnvController trainingEnvController;
    public string purpleGoalTag; //will be used to check if collided with purple goal
    public string blueGoalTag; //will be used to check if collided with blue goal

    void Start()
    {
        //envController = area.GetComponent<SoccerEnvController>();
        trainingEnvController = area.GetComponent<TrainingEnvController>();
    }

    void OnCollisionEnter(Collision col)
    {
        if (col.gameObject.CompareTag(purpleGoalTag)) //ball touched purple goal
        {
            //envController.GoalTouched(Team.Blue);
            trainingEnvController.GoalTouched(Team.Blue);
        }
        if (col.gameObject.CompareTag(blueGoalTag)) //ball touched blue goal
        {
            //envController.GoalTouched(Team.Purple);
            trainingEnvController.GoalTouched(Team.Purple);
        }
    }
}
