import os
import pandas as pd
import requests
from tqdm import tqdm
from googleapiclient.discovery import build
from dotenv import load_dotenv
import re

load_dotenv()
API_KEY = os.getenv("YOUTUBE_API_KEY")


CATEGORIES = {
    '10': 'Music',
    '17': 'Sports',
    '20': 'Gaming',
    '28': 'Science_Tech'
}

TARGET_PER_CATEGORY = 500

def get_youtube_service():
    return build('youtube', 'v3', developerKey=API_KEY)

def parse_duration(duration_iso):
    pattern = re.compile(r'PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?')
    match = pattern.match(duration_iso)
    if not match: return 0
    h, m, s = match.groups()
    return (int(h or 0) * 3600) + (int(m or 0) * 60) + int(s or 0)

def fetch_videos_recursively(youtube, category_id, target_amount, region_code):
    """
    Busca videos populares de uma categoria especifica usando o endpoint 'videos'.
    """
    videos = []
    next_page_token = None
    
    pbar = tqdm(total=target_amount, desc="Coletando metadados", leave=False)

    while len(videos) < target_amount:
        try:
            request = youtube.videos().list(
                part="snippet,statistics,contentDetails",
                chart="mostPopular",
                regionCode=region_code,
                videoCategoryId=category_id,
                maxResults=50,
                pageToken=next_page_token
            )
            response = request.execute()
            
            if 'items' not in response or not response['items']:
                break

            for item in response['items']:
                duration_sec = parse_duration(item['contentDetails']['duration'])
                if duration_sec < 120: continue

                thumbs = item['snippet']['thumbnails']
                thumb_url = thumbs.get('maxres', thumbs.get('high', thumbs.get('default')))['url']

                video_data = {
                    'video_id': item['id'],
                    'title': item['snippet']['title'],
                    'category_id': item['snippet']['categoryId'],
                    'category_name': CATEGORIES[category_id],
                    'view_count': int(item['statistics'].get('viewCount', 0)),
                    'thumbnail_url': thumb_url
                }
                videos.append(video_data)
                
                if len(videos) >= target_amount:
                    break
            
            pbar.update(len(videos) - pbar.n)
            
            next_page_token = response.get('nextPageToken')
            if not next_page_token:
                break
                
        except Exception as e:
            print(f"Erro na paginação: {e}")
            break
            
    pbar.close()
    return videos

def download_image(url, save_path):
    if os.path.exists(save_path): return True
    try:
        response = requests.get(url, stream=True, timeout=10)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(1024):
                    f.write(chunk)
            return True
    except:
        pass
    return False

def main():
    if not API_KEY:
        print("ERRO: API key não encontrada no arquivo .env")
        return

    youtube = get_youtube_service()
    all_data = []

    REGIONS = ['BR', 'US', 'GB', 'IN', 'JP', 'CA', 'PT', 'AR', 'KR', 'DE', 'FR', 'AU', 'ES', 'MX', 'RU']

    raw_img_dir = "data/raw/images"
    os.makedirs(raw_img_dir, exist_ok=True)
    
    csv_path = "data/raw/metadata.csv"
    existing_ids = set()
    if os.path.exists(csv_path):
        df_existing = pd.read_csv(csv_path)
        existing_ids = set(df_existing['video_id'].tolist())
        all_data = df_existing.to_dict('records')
        print(f"Carregados {len(all_data)} vídeos já existentes no CSV.")

    print(f"Iniciando coleta para categorias: {list(CATEGORIES.values())} ...")

    for cat_id, cat_name in CATEGORIES.items():
        print(f"Coletando: {cat_name} ...")

        current_count = len([x for x in all_data if x['category_name'] == cat_name])
        if current_count >= TARGET_PER_CATEGORY:
            print(f"  > Meta já atingida ({current_count}). Pulando...")
            continue

        for region in REGIONS:
            current_category_data = [x for x in all_data if x['category_name'] == cat_name]
            needed = TARGET_PER_CATEGORY - len(current_category_data)
            
            if needed <= 0:
                print(f"  > Meta atingida para {cat_name}!")
                break
            
            print(f"  > Buscando {needed} vídeos em {region}...")
            
            # Busca na região
            new_videos = fetch_videos_recursively(youtube, cat_id, needed, region)
            
            added_count = 0
            for vid in new_videos:
                if vid['video_id'] not in existing_ids:
                    existing_ids.add(vid['video_id'])
                    
                    filename = f"{vid['video_id']}.jpg"
                    save_path = os.path.join(raw_img_dir, filename)
                    if download_image(vid['thumbnail_url'], save_path):
                        vid['image_path'] = save_path
                        all_data.append(vid)
                        added_count += 1
            
            print(f"  > Adicionados {added_count} novos vídeos de {region}.")
    

    df = pd.DataFrame(all_data)
    csv_path = "data/raw/metadata.csv"
    df.to_csv(csv_path, index=False)

    print(f"Coleta concluída. Metadados salvos em {csv_path}")
    print("total de videos coletados:", len(df))

if __name__ == "__main__": 
    main()
