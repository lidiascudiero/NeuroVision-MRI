from monai.networks.nets import UNet


def build(cfg):
    return UNet(spatial_dims=3, in_channels=4, out_channels=3, norm="INSTANCE", **cfg["model"])
