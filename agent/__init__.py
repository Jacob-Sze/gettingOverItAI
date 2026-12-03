"""DQN agent for Getting Over It (CS 530 final project).

Layout:
    protocol.py  parse the mod's state line, write commands back (pure, testable)
    config.py    all tunable numbers in one place
    features.py  raw frame -> normalized observation vector
    reward.py    shaped reward (potential-based height shaping + new-max bonus + fall penalty)
    actions.py   macro-action table + Windows mouse backend for the real game
    env.py       Gym-style env (reset/step) shared by the real game and the mock
    mock_env.py  tiny 2D physics toy with the same interface, for testing without the game
    dqn.py       Q-network, replay buffer, DQN agent (Double DQN, target network)
    logger.py    transition logging (CSV) for later model-based work
    train.py     training / evaluation entry point
"""
