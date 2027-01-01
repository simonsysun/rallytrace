    // Diagnostic. Emit baseline, complete, clutter only, departure only,
    // incumbent regardless of threshold, margin and threshold.
    float *inc=result+8;
    inc[0]=result[0];inc[1]=result[1];
    if(inc[0]>0)recenter(inc,6);
    if(recover)recenter(backup,6);
    result[10]=margin;result[11]=risk;
    for(int arm=0;arm<4;arm++)for(int j=0;j<2;j++){
        bool keep=margin>((arm==1||arm==2)?risk:0);
        result[2*arm+j]=keep?inc[j]:((arm==1||arm==3)&&recover?backup[j]:0);
    }
}
