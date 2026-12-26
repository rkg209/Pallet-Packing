class Box:
    """A placed item on the pallet, storing dimensions, position and weight."""

    def __init__(
        self,
        length: int,
        width: int,
        height: int,
        x: int,
        y: int,
        z: int,
        weight: float = 0.0,
    ) -> None:
        self.size_x = length
        self.size_y = width
        self.size_z = height
        self.pos_x  = x
        self.pos_y  = y
        self.pos_z  = z
        self.weight = weight
