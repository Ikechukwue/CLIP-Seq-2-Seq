from encoder.encoder_training import EncoderTraining

def main():
    
    # Initialize the encoder training with the specified parameters
    encoder = EncoderTraining(
        name="training_enc_280725_token36_filt",
        batch_size=64,
        context_length=36,
        filter=True
    )
    encoder.load_datasets()  
    encoder.train()  

if __name__ == "__main__":
    main()
    
