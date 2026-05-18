def get_configs(dataset_name):
    if dataset_name in ['act']:
        import Configs.act as act
        return act.get_cfg_defaults()
    elif dataset_name in ['qvhighlight']:
        import Configs.qvhighlight as qvhighlight
        return qvhighlight.get_cfg_defaults()