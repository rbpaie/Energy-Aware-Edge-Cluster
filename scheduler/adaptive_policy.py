class AdaptivePolicy:
    def __init__(self, threshold_temp=70, threshold_latency=200):
        self.threshold_temp = threshold_temp
        self.threshold_latency = threshold_latency
        self.current_policy = "energy"

    def decide(self, avg_temp, p95_latency):
        if avg_temp > self.threshold_temp:
            self.current_policy = "temp_aware"
        elif p95_latency > self.threshold_latency:
            self.current_policy = "latency"
        else:
            self.current_policy = "energy"
        return self.current_policy
