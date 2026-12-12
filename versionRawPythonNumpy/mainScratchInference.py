from GemmaModel import Gemma3NumpyFast
from Llama3Model import Llama3Numpy

if __name__ == "__main__":

    # --- Exécution ---
    # Remplacez par le chemin local dans votre cache Hugging Face (ex: ~/.cache/huggingface/hub/models--google--gemma-3-1b-it/snapshots/...)
    modelPath ="../../../modelsIA/gemma3_1b"

    model = Gemma3NumpyFast(modelPath)
    print("Modèle Gemma 3 chargé avec succès !")
    result =model.generate("Quelle est la capitale de la France ? Soit bref")
    print("Résultat de la génération :", result)
    #model.chat()
    modelPathllama = "../../../modelsIA/llama3_1_1b"
    modelLlama = Llama3Numpy(modelPathllama)
    print("Modèle Llama3 chargé avec succès !")
    result =modelLlama.generate("Quelle est la capitale de la France ? Soit bref")
    print("Résultat de la génération :", result[0])