"""Copia a pasta compartilhada do OneDrive para o Google Drive. Rode no Google Colab.

So le o OneDrive. No Drive, nao apaga nada: arquivo com o mesmo tamanho e pulado, e
arquivo com o mesmo nome e outro tamanho e mantido e listado como conflito.
Se a sessao cair, rode de novo: continua de onde parou.
Confere TAMANHO, nao SHA-256. Um ZIP ja cortado no OneDrive chega cortado.
"""

from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEST = Path("/content/drive/MyDrive/urban-flood-stgnn/dataset")
FLUSH_BYTES = 15 * 2**30  # o cache do Drive usa o disco da VM; esvaziar periodicamente


def connect(link: str):
    """Abre o link anonimo; devolve a sessao, o site e o caminho da pasta compartilhada."""
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    # O SharePoint recusa rajadas com 429/503: esperar (respeita Retry-After) e repetir.
    retry = Retry(total=10, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    page = session.get(link, timeout=60)
    page.raise_for_status()
    url = urlparse(page.url)
    folder = parse_qs(url.query).get("id", [None])[0]
    if not folder:
        raise SystemExit("O link nao abriu a pasta sem login. Confira o compartilhamento.")
    site = f"{url.scheme}://{url.netloc}" + "/".join(folder.split("/")[:3])
    return session, site, folder


def api(site: str, kind: str, path: str, tail: str) -> str:
    value = quote(path.replace("'", "''"), safe="/")
    return f"{site}/_api/web/Get{kind}ByServerRelativePath(decodedurl='{value}'){tail}"


def walk(session, site: str, folder: str):
    """Gera (caminho_no_onedrive, tamanho) de todos os arquivos, recursivamente."""
    reply = session.get(
        api(site, "Folder", folder, "?$expand=Folders,Files"),
        headers={"Accept": "application/json;odata=nometadata"},
        timeout=120,
    )
    reply.raise_for_status()
    data = reply.json()
    for item in data["Files"]:
        yield item["ServerRelativeUrl"], int(item["Length"])
    for sub in data["Folders"]:
        yield from walk(session, site, sub["ServerRelativeUrl"])


def download(session, site: str, source: str, size: int, target: Path) -> None:
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    with session.get(api(site, "File", source, "/$value"), stream=True, timeout=600) as reply:
        reply.raise_for_status()
        with part.open("wb") as stream:
            for block in reply.iter_content(8 * 2**20):
                stream.write(block)
    if part.stat().st_size != size:
        raise OSError(f"tamanho recebido {part.stat().st_size} difere de {size}")
    part.rename(target)


def main() -> None:
    from google.colab import drive

    link = input("Cole o link de compartilhamento do OneDrive: ").strip()
    drive.mount("/content/drive")
    if not DEST.is_dir():
        raise SystemExit(f"Pasta de destino nao encontrada: {DEST}")
    session, site, root = connect(link)
    files = sorted(walk(session, site, root), key=lambda f: f[1])
    total = sum(size for _, size in files)
    print(f"{len(files)} arquivos, {total / 2**30:.1f} GiB no OneDrive")
    if input("Copiar? (s/n) ").strip().lower() != "s":
        return

    pending, failed, conflicts, copied = 0, [], [], 0
    for index, (source, size) in enumerate(files, 1):
        name = source[len(root) :].lstrip("/")
        target = DEST / name
        if target.exists():
            if target.stat().st_size != size:
                conflicts.append(name)
            continue
        try:
            download(session, site, source, size, target)
        except (OSError, requests.RequestException) as error:
            failed.append((name, type(error).__name__))
            session, site, _ = connect(link)  # o cookie anonimo pode expirar
            continue
        copied += 1
        pending += size
        if size > 2**28 or index % 200 == 0:
            print(f"[{index}/{len(files)}] {name} ({size / 2**30:.2f} GiB)", flush=True)
        if pending >= FLUSH_BYTES:
            print("Enviando o cache ao Drive...", flush=True)
            drive.flush_and_unmount()
            drive.mount("/content/drive")
            pending = 0
    drive.flush_and_unmount()
    print(f"Copiados: {copied}. Conflitos: {len(conflicts)}. Falhas: {len(failed)}.")
    for item in conflicts[:20] + failed[:20]:
        print("  ", item)
    if failed:
        print("Rode de novo para tentar apenas o que falta.")


if __name__ == "__main__":
    main()
