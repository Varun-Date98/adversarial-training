from argparse import ArgumentParser


def main():
    parser = ArgumentParser(description="Training script")

    parser.add_argument("--data_set", type=str, required=True,
                        help="Selects dataset to train on between MNIST and CIFAR-10")
    parser.add_argument("--batch_size", type=int, required=False,
                        help="Sets a batch size for data loaders, default 64", default=64)
    parser.add_argument("--lr", type=float, required=False,
                        help="Sets learning rate for training, default 0.001", default=0.001)
    parser.add_argument("--epochs", type=int, required=False,
                        help="Sets number of epochs to train, default 50", default=50)
    parser.add_argument("--checkpointing_frequency", type=int, required=False, default=10,
                        help="Sets frequency of checkpoint model artifacts during training, default 10")
    parser.add_argument("--epsilon", type=float, required=False, default=0.1,
                        help="Sets parameter epsilon for FGSM/PGD attack, default 0.1")
    parser.add_argument("--alpha", type=float, required=False, default=2/255,
                        help="Sets parameter alpha for PGD attack, default 2/255")

    args = parser.parse_args()
    training_description = """
    Training model with following settings:
    Dataset: {data_set}
    Batch size: {batch_size}
    Learning rate: {lr}
    Epochs: {epochs}
    Checkpoint Frequency: {checkpointing_frequency}
    Epsilon: {epsilon}
    Alpha: {alpha}
    """
    print(training_description.format(**vars(args)))


if __name__ == "__main__":
    main()
