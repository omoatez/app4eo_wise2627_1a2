from topic_a import main

JOB = "grid-1"
# After all four grid jobs finish, set this to the winning grid index (0–3).
WINNER = None

if __name__ == "__main__":
    arguments = ["--job", JOB, "--accelerator", "gpu"]
    if WINNER is not None:
        arguments += ["--winner", str(WINNER)]
    main(arguments)
