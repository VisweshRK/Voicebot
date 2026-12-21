from evals import conversation, retrieval, stt


def main():
    stt.run()
    result = retrieval.run()
    failures = conversation.run()
    print("Stage ranking requires real STT and LLM measurements; unavailable stages are unranked.")
    return int(bool(failures or result["constraint violations"]))


if __name__ == "__main__":
    raise SystemExit(main())
