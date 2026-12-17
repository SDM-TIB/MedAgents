"""Web deployment has no process execution tool. Only the skill reader is exposed."""


class Sandbox:
    def __init__(self, workspace, *args):
        self.workspace = workspace
