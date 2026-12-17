"""S2 · Slides 16–19 · UMLS index · Check the privately provided inputs against the frozen run and prepare the private run folder."""

from step2.s5_umls_concept_search.index.common import MR, WORK, digest, require

# Files of the two pinned model revisions that the run read. Nothing else is sent to the worker.
FILES = {
    "bioelx/config.json": "096ddbd13fbace881ef742827bddda2931ea90c1f47e446f131d78de966f8621",
    "bioelx/model.safetensors": "2a44ef52ae02aa8beef86ea7efaffaba26f6e39f5dbc16dd302144daebfac713",
    "bioelx/tokenizer.json": "19425429850acef2764884a635271f2b46a055be54dd7a60eef02dd6b86414ac",
    "bioelx/tokenizer_config.json": "7de7abbf5eec7b28515de9b84217ea008b2549fbb0a41dfb59e4f684d6deab11",
    "liquid/config.json": "ae9500abc24c5ca2ac016af57442cf5983d3f9a9e6d78302ee86ec4e91e71bd6",
    "liquid/configuration_medextractor.py": "da64610b3756bee1407720234f653d1d40d2b286335923bc0012594f27c3611f",
    "liquid/model.safetensors": "8353df7a52778d96170a90f0f14520bc3c08c7814c2ad477db8aed51da4708cc",
    "liquid/modeling_lfm2_bidirectional.py": "f171f518be2a07da48b17fdea5655cad0a2452ab548e90e8ae903143686647e2",
    "liquid/modeling_medextractor.py": "e25d26f13c0ee5f6c06dae310f7042d617b06ff7bab0c785c6e557511928132f",
    "liquid/special_tokens_map.json": "03de0f13c1ba6ffdc6051cded0d0276f9eedb712ee0f5d4b16a102ea280dab5b",
    "liquid/tokenizer.json": "1efc3a6609abf6b63b1f47188d139f3b59973a6a434dffe970a7261a51ed2711",
    "liquid/tokenizer_config.json": "016985c5cbbde5da8a08e904472e8b280bcf5cb84c43c6af0721ca0c21adf121",
    "MRCONSO.RRF": MR,
}


def main():
    require(WORK.is_dir(), "Set UMLS_WORK to an existing private run folder")
    for name, expected in FILES.items():
        path = WORK / "inputs" / name
        require(path.is_file() and not path.is_symlink(), "missing input " + name)
        require(digest(path) == expected, "unexpected input " + name)
        print("verified", name, flush=True)
    require(not (WORK / "inputs/liquid/__init__.py").exists(), "Unexpected model folder")
    for folder in ("artifacts", "scratch", "logs"):
        (WORK / folder).mkdir(mode=0o700, exist_ok=True)
    print("Inputs match the frozen run")


if __name__ == "__main__":
    main()
