from django.urls import path
from Engine import views

app_name = 'Engine'

urlpatterns = [
    path('', views.HomePage, name='HomePage'),
    path('DetectText/', views.DetectText, name='DetectText'),
    path('DetectDocument/', views.DetectDocument, name='DetectDocument'),
    path('TrainDocTypeML/', views.TrainDocTypeML, name='TrainDocTypeML'),
]
