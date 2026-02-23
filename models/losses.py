import torch


def optimizer(args, network):
    if args["which_optimizer"] == 'Adam':
        opt = torch.optim.Adam(params=network.parameters(), lr=args['optimizers']['lr'],
                               weight_decay=args['optimizers']['weight_decay'])
    elif args["which_optimizer"] == 'SGD':
        opt = torch.optim.SGD(params=network.parameters(), lr=args['optimizers']['lr'], momentum=0.9, weight_decay=1e-4)
    elif args["which_optimizer"] == 'RAdam':
        opt = torch.optim.RAdam(
            params=network.parameters(), lr=args['optimizers']['lr'], weight_decay=args['optimizers']['weight_decay'])
    else:
        raise ValueError("Unknown Optimizer {}. It should be Adam, SGD, or RAdam".format(args["which_optimizer"]))
    return opt


def scheduler(args, opt):
    if args["scheduler"]["type"] == 'Reduce':
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='min', factor=args["scheduler"]['lr_factor'], patience=args["scheduler"]["patience"])
    else:
        # args["scheduler"]["type"] == 'Step':
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.9)
    return sched


def criterion(args, reduction='sum'):
    if args["which_losses"] == 'MSE':
        func = torch.nn.MSELoss(reduction=reduction)
    elif args["which_losses"] == 'BCE':
        # Caution: there is a sigmoid in BCEWithLogitsLoss
        # func = torch.nn.BCEWithLogitsLoss()
        func = torch.nn.BCELoss(reduction=reduction)
    elif args["which_losses"] == 'CE':
        # Caution: there is a Logsoftmax in CrossEntropyLoss
        func = torch.nn.CrossEntropyLoss(reduction=reduction)
        # func = torch.nn.NLLLoss(reduction=reduction)
    else:
        raise ValueError("Unknown Criterion {}.".format(args["which_losses"]))
    return func
