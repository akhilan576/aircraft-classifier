from app import app

html = app.test_client().get("/").get_data(as_text=True)
names = ["B-2 Spirit", "F-15 Eagle", "F-16 Fighting Falcon", "F/A-18 Hornet family", "Eurofighter Typhoon"]
print("names present:", {name: name in html for name in names})
print("ids present:", {key: f'id:"{key}"' in html for key in ["b2", "f15", "f16", "f18", "ef2000"]})
print("old ids present:", {key: f'id:"{key}"' in html for key in ["f14", "f22", "f35"]})
print("svg card count:", html.count("art sil"))
print("JS entries:", html.count('{id:"'))
