import time, requests, uuid, random, argparse

SCHEDULER_URL = "http://scheduler:8000/infer"

def generate(rate, duration_sec, model):
    end = time.time() + duration_sec
    count = 0

    while time.time() < end:
        task = {
            "task_id": str(uuid.uuid4()),
            "model": model,
            "payload": {"dummy": "data"}
        }
        try:
            requests.post(SCHEDULER_URL, json=task, timeout=10)
            count += 1
        except Exception as e:
            print("request failed", e)

        time.sleep(random.expovariate(rate))

    print("Finished. total tasks:", count)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=1.0, help="Requests per second")
    parser.add_argument("--duration", type=int, default=900, help="Duration in seconds")
    parser.add_argument("--model", type=str, default="mobilenet_v3")
    args = parser.parse_args()

    generate(args.rate, args.duration, args.model)
