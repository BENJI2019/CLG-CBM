def get_model(model_name, args):
    name = model_name.lower()
    if name == "playground":
        from models.clgcbm import Player
        return Player(args)
    elif name == "lora_clgcbm":
        from models.clgcbm_lora import LoRACLGCBM
        return LoRACLGCBM(args)
    else:
        assert 0, f"Unknown model name: {model_name}"
