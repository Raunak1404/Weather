from weather_stgnn.training import PhysicsLambdaScheduler


def test_physics_lambda_scheduler_warms_up_then_ramps():
    scheduler = PhysicsLambdaScheduler(target_lambda=0.5, warmup_epochs=5, ramp_epochs=10)

    assert [scheduler.value(i) for i in range(5)] == [0.0] * 5
    assert scheduler.value(5) == 0.05
    assert scheduler.value(9) == 0.25
    assert scheduler.value(14) == 0.5
    assert scheduler.value(20) == 0.5
