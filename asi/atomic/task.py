class TaskSettings:
    def make_reward(self) -> callable:
        raise NotImplementedError
    
    def make_warp_reward(self) -> callable:
        raise NotImplementedError

    def for_planning(self):
        return self

    def for_morphology_scoring(self):
        return self
